import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch_geometric.data import Data

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import train_gnn
from train_gnn import logistic_regression, score_predictions, train_with_early_stopping, tune_thresholds


def synthetic_graphs(count=20, labels=2):
    """Tiny random graphs with the same fields train_gnn.py builds; no report data."""
    generator = torch.Generator().manual_seed(0)
    graphs = []
    for index in range(count):
        nodes = 4
        y = torch.tensor([[index % 2, (index // 2) % 2][:labels]], dtype=torch.float32)
        graphs.append(
            Data(
                x=torch.randn(nodes, 8, generator=generator) + y[0, 0],
                edge_index=torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]]),
                edge_type=torch.tensor([0, 2, 1, 3, 0, 2]),
                y=y,
                report=torch.zeros(1, 4),
            )
        )
    return graphs


class ThresholdTests(unittest.TestCase):
    def test_threshold_maximizes_f1_per_tactic(self):
        y_true = np.array([[1, 0], [1, 0], [0, 1], [0, 0]])
        probabilities = np.array([[0.3, 0.1], [0.25, 0.2], [0.1, 0.9], [0.05, 0.6]])
        thresholds = tune_thresholds(y_true, probabilities)
        self.assertTrue(0.1 < thresholds[0] <= 0.25)
        self.assertTrue(0.6 < thresholds[1] <= 0.9)

    def test_tactic_without_positives_keeps_half(self):
        thresholds = tune_thresholds(np.array([[0], [0]]), np.array([[0.2], [0.8]]))
        self.assertEqual(thresholds[0], 0.5)

    def test_scoring_includes_auc_for_a_single_label(self):
        y_true = np.array([[1], [0], [1], [0]])
        scores = score_predictions(y_true, np.array([[0.9], [0.2], [0.6], [0.7]]))
        self.assertAlmostEqual(scores["macro_auc"], 0.75)

    def test_scoring_uses_per_row_thresholds(self):
        y_true = np.array([[1], [0]])
        probabilities = np.array([[0.3], [0.2]])
        self.assertEqual(score_predictions(y_true, probabilities)["macro_f1"], 0.0)
        thresholds = np.full_like(probabilities, 0.25)
        self.assertEqual(score_predictions(y_true, probabilities, thresholds)["macro_f1"], 1.0)


class LogisticRegressionTests(unittest.TestCase):
    def test_returns_one_column_per_label_for_one_or_many_labels(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(30, 4))
        train, test = np.arange(20), np.arange(20, 30)
        one_label = (features[:, :1] > 0).astype(int)
        two_labels = (features[:, :2] > 0).astype(int)
        self.assertEqual(logistic_regression(features, one_label, train, test).shape, (10, 1))
        self.assertEqual(logistic_regression(features, two_labels, train, test).shape, (10, 2))


class EndToEndTests(unittest.TestCase):
    """Runs main() on 40 tiny synthetic graphs for both targets (no report data)."""

    def write_inputs(self, folder: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
        graphs = []
        with (folder / "source.jsonl").open("w", encoding="utf-8") as source:
            for index in range(40):
                report_id = str(1000 + index)
                tactic = "Fear" if index % 2 else "Authority"
                source.write(json.dumps({"scam_id": report_id, "narrative": f"synthetic report {index} {tactic}",
                                         "psychological_tactics": [tactic]}) + "\n")
                graphs.append({
                    "report_id": report_id,
                    "x": torch.randn(3, 6) + index % 2,
                    "edge_index": torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
                    "edge_type": torch.tensor([0, 1, 0, 1]),
                })
        dataset = {"graphs": graphs, "categories": {}, "relations": ["A"], "num_relations": 2, "text_dimension": 4}
        torch.save(dataset, folder / "graphs.pt")
        rows = ["scam_id,dollars_lost_num,scam_type"] + [
            f"{1000 + i},{'100' if i % 2 else ''},{'Phishing' if i % 3 else 'Online Purchase'}" for i in range(40)
        ]
        (folder / "bbb.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        return folder / "graphs.pt", folder / "source.jsonl", folder / "bbb.csv"

    def run_main(self, arguments: list[str], source: pathlib.Path) -> None:
        with mock.patch.object(train_gnn, "SOURCE_PATH", source), mock.patch.object(train_gnn, "EPOCHS", 2), \
                mock.patch.object(train_gnn, "MAX_EPOCHS", 3), mock.patch.object(sys, "argv", ["train_gnn.py", *arguments]):
            train_gnn.main()

    def test_both_targets_run_and_write_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            graphs, source, bbb = self.write_inputs(folder)

            self.run_main(["--graphs", str(graphs), "--repeats", "1", "--output", str(folder / "tactics.json")], source)
            tactics = json.loads((folder / "tactics.json").read_text(encoding="utf-8"))
            self.assertEqual([row["label"] for row in tactics["target_labels"]], ["Authority", "Fear"])
            self.assertIn("rgcn_plus_report", tactics["scores"])

            self.run_main(["--graphs", str(graphs), "--repeats", "1", "--target", "lost_money", "--loss-csv",
                           str(bbb), "--output", str(folder / "loss.json")], source)
            loss = json.loads((folder / "loss.json").read_text(encoding="utf-8"))
            self.assertEqual(loss["target_labels"], [{"label": "Lost money", "positive": 20, "negative": 20}])
            self.assertEqual(set(loss["scores"]), {"majority_baseline", *train_gnn.LOSS_MODELS})
            for name in train_gnn.LOSS_MODELS:
                self.assertTrue(0 <= loss["scores"][name]["macro_auc"]["mean"] <= 1, name)


class OutputNameTests(unittest.TestCase):
    def test_outputs_are_named_after_the_graph_file(self):
        results = train_gnn.STEP3_ROOT / "results"
        self.assertEqual(
            train_gnn.default_output(results / "stage1_2238_graphs.pt", "tactics"),
            results / "stage1_2238_graphs_tactics_metrics.json",
        )
        self.assertEqual(
            train_gnn.default_output(results / "stage1_625_graphs.pt", "lost_money"),
            results / "stage1_625_graphs_lost_money_metrics.json",
        )


class EarlyStoppingTests(unittest.TestCase):
    def test_runs_on_synthetic_graphs_and_returns_valid_outputs(self):
        original = train_gnn.MAX_EPOCHS, train_gnn.PATIENCE
        train_gnn.MAX_EPOCHS, train_gnn.PATIENCE = 5, 2
        try:
            graphs = synthetic_graphs()
            train, test = np.arange(15), np.arange(15, 20)
            probabilities, thresholds, kept_epoch = train_with_early_stopping(graphs, train, test, 4, seed=1)
        finally:
            train_gnn.MAX_EPOCHS, train_gnn.PATIENCE = original
        self.assertEqual(probabilities.shape, (5, 2))
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
        self.assertEqual(thresholds.shape, (2,))
        self.assertTrue(1 <= kept_epoch <= 5)


if __name__ == "__main__":
    unittest.main()

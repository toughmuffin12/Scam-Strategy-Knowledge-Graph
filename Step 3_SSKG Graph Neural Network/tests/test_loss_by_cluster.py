import pathlib
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from loss_by_cluster import analyze, choose_k, compare, expected_loss, graph_vectors, load_bbb, tactic_group


class GraphVectorTests(unittest.TestCase):
    def test_uses_text_columns_only_and_normalizes(self):
        dataset = {
            "text_dimension": 2,
            "graphs": [
                # Text part [3, 0] and [1, 0] averages to [2, 0]; the last column is a one-hot attribute.
                {"report_id": "a", "x": torch.tensor([[3.0, 0.0, 1.0], [1.0, 0.0, 0.0]])},
                {"report_id": "b", "x": torch.tensor([[0.0, 5.0, 1.0]])},
            ],
        }
        report_ids, vectors = graph_vectors(dataset)
        self.assertEqual(report_ids, ["a", "b"])
        np.testing.assert_allclose(vectors, [[1.0, 0.0], [0.0, 1.0]])


class ClusteringTests(unittest.TestCase):
    def test_both_methods_find_well_separated_groups(self):
        rng = np.random.default_rng(0)
        centers = np.eye(4) * 10
        vectors = np.vstack([center + rng.normal(scale=0.1, size=(15, 4)) for center in centers])
        for method in ("kmeans", "hierarchical"):
            k, scores = choose_k(vectors, method, range(2, 7))
            self.assertEqual(k, 4, method)
            self.assertEqual(set(scores), set(range(2, 7)))


class LossTests(unittest.TestCase):
    def test_blank_amount_is_no_loss_and_other_columns_are_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "bbb.csv"
            path.write_text(
                "scam_id,description,dollars_lost_num,scam_type\n1,text,250,Phishing\n2,text,,\n3,text,10,Other\n",
                encoding="utf-8",
            )
            amounts, scam_types = load_bbb(path, {"1", "2"})
            self.assertEqual(amounts, {"1": 250.0, "2": 0.0})
            self.assertEqual(scam_types, {"1": "Phishing", "2": "Unknown"})
            with self.assertRaisesRegex(ValueError, "no row"):
                load_bbb(path, {"1", "9"})

    def test_tactic_groups_cap_at_five(self):
        self.assertEqual(tactic_group(["a"]), "1")
        self.assertEqual(tactic_group(list("abcdef")), "5+")

    def test_expected_loss_is_the_rate_of_each_reports_group(self):
        lost = {"a": True, "b": False, "c": True}
        expected = expected_loss(["a", "b", "c"], lost, {"a": "x", "b": "x", "c": "y"})
        self.assertEqual(expected, {"a": 0.5, "b": 0.5, "c": 1.0})

    def test_compare_against_an_expectation(self):
        result = compare(["a", "b"], {"a": True, "b": True}, {"a": 0.5, "b": 0.5})
        self.assertEqual(result["expected_rate"], 0.5)
        self.assertEqual(result["difference"], 0.5)
        self.assertAlmostEqual(result["z_score"], 1 / np.sqrt(0.5))

    def test_cluster_explained_by_scam_type_shows_no_difference_from_it(self):
        # Cluster 0 is all Online Purchase (always lost money); cluster 1 all Phishing (never).
        report_ids = ["a", "b", "c", "d"]
        lost = {"a": True, "b": True, "c": False, "d": False}
        amounts = {"a": 10.0, "b": 30.0, "c": 0.0, "d": 0.0}
        tactics = {report_id: ["Fear"] for report_id in report_ids}
        scam_types = {"a": "Online Purchase", "b": "Online Purchase", "c": "Phishing", "d": "Phishing"}
        result = analyze(report_ids, {"kmeans": np.array([0, 0, 1, 1])}, lost, amounts, tactics, scam_types)
        first, second = result["methods"]["kmeans"]["clusters"]
        self.assertEqual(first["lost_money_rate"], 1.0)
        self.assertEqual(first["vs_tactic_count"]["difference"], 0.5)
        self.assertEqual(first["vs_scam_type"]["difference"], 0.0)
        self.assertEqual(first["median_loss_usd"], 20.0)
        self.assertIsNone(second["median_loss_usd"])
        self.assertEqual(result["methods"]["kmeans"]["assignments"], {"a": 0, "b": 0, "c": 1, "d": 1})
        self.assertEqual([row["group"] for row in result["by_scam_type"]], ["Online Purchase", "Phishing"])


if __name__ == "__main__":
    unittest.main()

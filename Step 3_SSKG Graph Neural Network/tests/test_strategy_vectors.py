import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))

import loss_by_cluster
import strategy_vectors
import test_train_gnn
import train_gnn


class TacticMatrixTests(unittest.TestCase):
    def test_keeps_tactics_with_enough_support(self):
        report_ids = [str(i) for i in range(40)]
        tactics = {r: {"Fear"} if int(r) % 2 else {"Authority", "Rare"} if r == "0" else {"Authority"} for r in report_ids}
        kept, y = strategy_vectors.tactic_matrix(report_ids, tactics)
        self.assertEqual(kept, ["Authority", "Fear"])  # "Rare" has one report, below MIN_CLASS_SUPPORT
        np.testing.assert_array_equal(y[:2], [[1, 0], [0, 1]])


class PipelineTests(unittest.TestCase):
    """strategy_vectors.py -> loss_by_cluster.strategy_vectors, on synthetic data."""

    def test_vectors_feed_clustering(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            graphs, source, _ = test_train_gnn.EndToEndTests.write_inputs(None, folder)
            vectors_path = folder / "vectors.pt"

            with mock.patch.object(strategy_vectors, "SOURCE_PATH", source), \
                    mock.patch.object(train_gnn, "MAX_EPOCHS", 3), \
                    mock.patch.object(sys, "argv", ["strategy_vectors.py", "--graphs", str(graphs),
                                                    "--output", str(vectors_path)]):
                strategy_vectors.main()
            saved = torch.load(vectors_path, weights_only=True)
            self.assertEqual(tuple(saved["vectors"].shape), (40, train_gnn.HIDDEN_DIM))
            self.assertEqual(saved["trained_on"], ["Authority", "Fear"])

            report_ids, vectors = loss_by_cluster.strategy_vectors(vectors_path)
            self.assertEqual(report_ids, [str(1000 + i) for i in range(40)])
            lengths = np.linalg.norm(vectors, axis=1)
            np.testing.assert_allclose(lengths[lengths > 0], 1, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()

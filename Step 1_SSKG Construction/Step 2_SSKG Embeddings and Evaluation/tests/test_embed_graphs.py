import pathlib
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from embed_graphs import graph_text_units


class GraphEmbeddingTextTests(unittest.TestCase):
    def test_graph_units_preserve_directed_relationships_and_evidence(self):
        record = {
            "graph": {"report_id": "fixture"},
            "nodes": [
                {
                    "node_id": "a",
                    "entity_type": "Actor",
                    "label": "caller",
                    "description": "An unidentified caller.",
                    "evidence": {"quote": "the caller contacted me"},
                },
                {
                    "node_id": "b",
                    "entity_type": "Event",
                    "label": "contact",
                    "description": "A phone contact.",
                },
            ],
            "edges": [
                {
                    "source_id": "a",
                    "target_id": "b",
                    "relation_type": "PERFORMS",
                    "relation_normalized": "PERFORMS",
                    "description": "The caller made contact.",
                    "evidence": {"quote": "the caller contacted me"},
                }
            ],
        }

        units = graph_text_units(record)

        self.assertIn("Node type: Actor", units[0])
        self.assertIn("Evidence: the caller contacted me", units[0])
        self.assertIn("caller --[PERFORMS]--> contact", units[-1])

    def test_graph_with_no_nodes_or_edges_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no nodes or edges"):
            graph_text_units({"graph": {}, "nodes": [], "edges": []})


if __name__ == "__main__":
    unittest.main()

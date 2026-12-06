import json
import pathlib
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from build_graphs import (
    NONE,
    OTHER,
    RESULTS,
    build_vocabularies,
    default_output,
    drop_outcome_events,
    graph_structure,
    is_outcome_event,
    load_graphs,
    relation_name,
)


def stage1_record():
    """Shape of the current Stage 1 graphs (top-level report_id, node_class, relation_family)."""
    return {
        "report_id": "fixture",
        "nodes": [
            {"node_id": "a", "node_class": "Entity", "label": "caller", "description": "An unidentified caller."},
            {
                "node_id": "b",
                "node_class": "Event",
                "label": "caller asks for payment",
                "description": "A request.",
                "realization_status": "performed",
                "modality": "actual",
                "polarity": "positive",
                "speech_act": "request",
            },
            {
                "node_id": "c",
                "node_class": "Event",
                "label": "send gift cards",
                "description": "Requested payment.",
                "realization_status": "unknown",
                "modality": "requested",
                "polarity": "positive",
            },
        ],
        "edges": [
            {"source_id": "a", "target_id": "b", "relation_family": "semantic_role", "predicate_raw": "speaker"},
            {"source_id": "b", "target_id": "c", "relation_family": "dependency", "predicate_raw": "requests"},
            {"source_id": "b", "target_id": "missing", "relation_family": "interaction"},
        ],
    }


def refined_record():
    """Shape of the earlier refined sskg_graph_v1 graphs (graph.report_id, entity_type, relation_type)."""
    return {
        "graph": {"report_id": "old"},
        "nodes": [
            {"node_id": "a", "entity_type": "Actor", "label": "caller", "description": "A caller."},
            {"node_id": "b", "entity_type": "Action", "label": "pay", "description": "Pay.", "status": "requested"},
        ],
        "edges": [
            {"source_id": "a", "target_id": "b", "relation_type": "asks", "relation_normalized": "REQUESTS_ACTION"},
        ],
    }


class BuildGraphTests(unittest.TestCase):
    def test_relation_family_is_preferred_then_older_relation_names(self):
        self.assertEqual(relation_name({"relation_family": "temporal", "predicate_raw": "preceded"}), "TEMPORAL")
        self.assertEqual(relation_name({"relation_type": "asks", "relation_normalized": "REQUESTS_ACTION"}), "REQUESTS_ACTION")
        self.assertEqual(relation_name({"relation_type": "performs", "relation_normalized": "UNMAPPED"}), "PERFORMS")
        self.assertEqual(relation_name({}), OTHER)

    def test_rare_relations_and_categories_are_grouped_as_other(self):
        categories, relations = build_vocabularies([stage1_record()], top_relations=1, top_categories=1)
        self.assertEqual(len(relations), 2)
        self.assertEqual(relations[-1], OTHER)
        self.assertEqual(categories["node_class"], ["Event".lower(), OTHER, NONE])

    def test_edges_are_reversed_and_unknown_endpoints_skipped(self):
        record = stage1_record()
        categories, relations = build_vocabularies([record])
        structure = graph_structure(record, categories, relations)

        self.assertEqual(structure["report_id"], "fixture")
        self.assertEqual(structure["skipped_edges"], 1)
        self.assertEqual(structure["edge_index"], [[0, 1, 1, 2], [1, 0, 2, 1]])
        forward, reverse = structure["edge_type"][0], structure["edge_type"][1]
        self.assertEqual(reverse, forward + len(relations))
        self.assertEqual(relations[forward], "SEMANTIC_ROLE")

    def test_missing_event_attributes_use_none(self):
        record = stage1_record()
        categories, relations = build_vocabularies([record])
        structure = graph_structure(record, categories, relations)
        entity_status = structure["categorical_ids"]["realization_status"][0]
        self.assertEqual(categories["realization_status"][entity_status], NONE)
        self.assertEqual(structure["node_texts"][0], "caller. An unidentified caller")

    def test_earlier_refined_graph_format_still_converts(self):
        record = refined_record()
        categories, relations = build_vocabularies([record])
        structure = graph_structure(record, categories, relations)
        self.assertEqual(structure["report_id"], "old")
        self.assertIn("requested", categories["realization_status"])
        self.assertEqual(relations[structure["edge_type"][0]], "REQUESTS_ACTION")

    def test_folder_of_raw_graph_files_loads(self):
        with tempfile.TemporaryDirectory() as folder:
            report_folder = pathlib.Path(folder) / "fixture"
            report_folder.mkdir()
            (report_folder / "raw_graph.json").write_text(json.dumps(stage1_record()), encoding="utf-8")
            records = load_graphs(pathlib.Path(folder))
        self.assertEqual([record["report_id"] for record in records], ["fixture"])

    def test_outcome_events_are_payments_that_happened_or_did_not(self):
        def event(label, **fields):
            return {"node_id": "e", "node_class": "Event", "label": label, **fields}

        self.assertTrue(is_outcome_event(event("Paid 720 USD by Western Union", modality="actual")))
        self.assertTrue(is_outcome_event(event("Narrator did not pay", modality="actual", realization_status="not_performed")))
        self.assertTrue(is_outcome_event(event("Sent $50")))
        self.assertFalse(is_outcome_event(event("caller asks for payment", modality="actual", speech_act="request")))
        self.assertFalse(is_outcome_event(event("send gift cards", modality="requested")))
        self.assertFalse(is_outcome_event(event("Will receive a refund", modality="promised")))
        self.assertFalse(is_outcome_event(event("Caller transfers the narrator", modality="actual")))
        self.assertFalse(is_outcome_event({"node_id": "a", "node_class": "Entity", "label": "PayPal"}))

    def test_dropping_outcome_events_removes_their_edges(self):
        record = stage1_record()
        record["nodes"].append(
            {"node_id": "d", "node_class": "Event", "label": "Victim paid the caller", "modality": "actual"}
        )
        record["edges"].append({"source_id": "c", "target_id": "d", "relation_family": "temporal"})
        masked, removed = drop_outcome_events(record)
        self.assertEqual(removed, 1)
        self.assertEqual([node["node_id"] for node in masked["nodes"]], ["a", "b", "c"])
        self.assertNotIn("d", {edge["target_id"] for edge in masked["edges"]})
        self.assertEqual(len(record["nodes"]), 4, "the input record is not changed")

    def test_folder_of_graph_learning_files_loads_their_original_records(self):
        import torch
        from torch_geometric.data import Data

        record = stage1_record()
        with tempfile.TemporaryDirectory() as folder:
            graph = Data(x=torch.zeros(3, 4), report_id="fixture")
            graph.node_attributes = record["nodes"]
            graph.edge_attributes = record["edges"]
            torch.save(graph, pathlib.Path(folder) / "fixture.pt")
            records = load_graphs(pathlib.Path(folder))
        self.assertEqual(records, [{"report_id": "fixture", "nodes": record["nodes"], "edges": record["edges"]}])

    def test_outputs_are_named_by_graph_count(self):
        self.assertEqual(default_output(625, masked=False), RESULTS / "stage1_625_graphs.pt")
        self.assertEqual(default_output(2238, masked=True), RESULTS / "stage1_2238_graphs_outcome_masked.pt")

    def test_graph_with_no_nodes_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no nodes"):
            graph_structure({"report_id": "x", "nodes": [], "edges": []}, {}, [OTHER])


if __name__ == "__main__":
    unittest.main()

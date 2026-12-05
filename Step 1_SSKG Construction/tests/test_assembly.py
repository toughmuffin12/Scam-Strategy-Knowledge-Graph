from __future__ import annotations
import hashlib, json, pathlib, tempfile, unittest
from sskg_construction.assemble import assemble_report
from sskg_construction.evidence import EvidenceError, locate_quote
from sskg_construction.schema_io import validator_for
from sskg_construction.validate import validate_graph

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT = "Alex said, 'Send $50.' I refused the request. Later Alex asked again. I sent nothing."
DIGEST = hashlib.sha256(TEXT.encode()).hexdigest()


def ev(local_id, quote, status, kind="occurrence", speech=None, speaker=None, polarity="positive", modality="actual"):
    return {"local_id": local_id, "event_type": "request" if speech == "request" else "response", "label": "request" if speech == "request" else "response", "description": "Reported interaction", "event_kind": kind, "realization_status": status, "modality":modality,
        "assertion": {"source_kind": "narrator", "source_entity_ref": "narrator", "epistemic_status": "reported"},
        "polarity": polarity, "speech_act": speech, "speaker_ref": speaker, "arguments": [], "temporal_mentions": [], "duration_text": None, "frequency_text": None, "evidence": [{"quote": quote}]}


def fixture():
    p1 = {"report_id": "r1", "narrative_sha256": DIGEST,
        "entities": [
            {"local_id": "alex", "entity_type": "person", "name": "Alex", "description": "Caller identified as Alex", "evidence": {"quote": "Alex said"}},
            {"local_id": "narrator", "entity_type": "person", "name": "Narrator", "description": "Report narrator", "evidence": {"quote": "I refused the request"}}],
        "events": [
            ev("request1", "Alex said, 'Send $50.'", "performed", "communication", "request", "alex"),
            ev("payment_prop1", "Send $50.", "unknown", "proposition", None, None, modality="requested"),
            ev("refusal1", "I refused the request.", "performed", "communication", "refusal", "narrator"),
            ev("request2", "Later Alex asked again.", "performed", "communication", "request", "alex"),
            ev("payment_negated", "I sent nothing.", "not_performed", "proposition", None, None, "negative")]}
    p1["events"][1]["label"] = "send $50"
    p1["events"][1]["event_type"] = "payment"
    p1["events"][4]["label"] = "send payment"
    p1["events"][4]["event_type"] = "payment"
    p2 = {"report_id": "r1", "narrative_sha256": DIGEST,
        "relations": [
            {"local_id": "rel1", "source_ref": "request1", "target_ref": "payment_prop1", "predicate_raw": "REQUESTS_CONTENT", "relation_family": "interaction", "temporal_kind": None, "description": "Request communicates a proposed payment", "certainty": "explicit", "evidence": [{"quote": "Alex said, 'Send $50.'"}]},
            {"local_id": "rel2", "source_ref": "refusal1", "target_ref": "request1", "predicate_raw": "RESPONDS_TO", "relation_family": "interaction", "temporal_kind": None, "description": "Refusal responds to the request", "certainty": "explicit", "evidence": [{"quote": "I refused the request."}]},
            {"local_id": "rel3", "source_ref": "refusal1", "target_ref": "request2", "predicate_raw": "PRECEDES", "relation_family": "temporal", "temporal_kind": "precedence", "description": "The refusal occurs before the later request", "certainty": "explicit", "evidence": [{"quote": "I refused the request. Later Alex asked again."}]}],
        "event_inventory_issues": []}
    return p1, p2


class EvidenceTests(unittest.TestCase):
    def test_unique_exact_quote_offsets(self):
        span = locate_quote("abc xyz", "xyz")
        self.assertEqual((span["start_char"], span["end_char"]), (4, 7))
        self.assertEqual(span["offset_unit"], "unicode_codepoint")

    def test_empty_and_ambiguous_quotes_rejected(self):
        for text, quote, code in [("abc", "", "empty_quote"), ("same same", "same", "ambiguous_quote"), ("abc", "no", "quote_not_found")]:
            with self.subTest(code=code), self.assertRaises(EvidenceError) as cm:
                locate_quote(text, quote)
            self.assertEqual(cm.exception.reason, code)


class AssemblyTests(unittest.TestCase):
    def setUp(self): self.p1, self.p2 = fixture()

    def test_schema_and_valid_graph_with_request_refusal_repeat_and_negation(self):
        graph = assemble_report("r1", TEXT, self.p1, self.p2, ROOT / "schemas")
        self.assertEqual(graph["status"], "complete")
        self.assertEqual(len(graph["nodes"]), 7)
        self.assertEqual(len(graph["edges"]), 6)
        events = [n for n in graph["nodes"] if n["node_class"] == "Event"]
        same_label = [n for n in events if n["label"] == "request"]
        self.assertEqual(len(same_label), 2)
        self.assertNotEqual(same_label[0]["node_id"], same_label[1]["node_id"])
        props = {n["local_id"]: n for n in events}
        self.assertEqual(props["payment_prop1"]["modality"], "requested")
        self.assertEqual(props["payment_negated"]["realization_status"], "not_performed")
        self.assertFalse(any(n["realization_status"] == "performed" and "payment" in n["label"] for n in events))
        self.assertEqual(validate_graph(graph, TEXT), [])
        errs = list(validator_for(ROOT / "schemas", "incident_graph.schema.json").iter_errors(graph))
        self.assertEqual(errs, [])

    def test_unknown_endpoint_is_audited_not_created(self):
        self.p2["relations"][0]["target_ref"] = "missing"
        graph = assemble_report("r1", TEXT, self.p1, self.p2, ROOT / "schemas")
        self.assertFalse(any(n.get("local_id") == "missing" for n in graph["nodes"]))
        self.assertTrue(any(x["reason"] == "unknown_or_rejected_endpoint" for x in graph["unresolved"]))

    def test_duplicate_local_ids_reject_ambiguous_records(self):
        self.p1["events"].append(dict(self.p1["events"][0]))
        graph = assemble_report("r1", TEXT, self.p1, self.p2, ROOT / "schemas")
        self.assertFalse(any(n.get("local_id") == "request1" for n in graph["nodes"]))
        self.assertTrue(any(x["reason"] == "duplicate_local_id_ambiguous" for x in graph["unresolved"]))

    def test_invalid_entity_evidence_rejects_node_and_dependent_role(self):
        self.p1["entities"][0]["evidence"]["quote"] = "invented"
        self.p1["events"][0]["arguments"] = [{"role": "agent", "entity_ref": "alex", "evidence": {"quote": "Alex said"}}]
        graph = assemble_report("r1", TEXT, self.p1, self.p2, ROOT / "schemas")
        self.assertFalse(any(n.get("local_id") == "alex" for n in graph["nodes"]))
        self.assertTrue(any(x["reason"] == "quote_not_found" for x in graph["unresolved"]))
        self.assertTrue(any(x["reason"] == "unresolved_entity_reference" for x in graph["unresolved"]))

    def test_ambiguous_and_empty_evidence_rejected_without_guessing(self):
        self.p1["entities"][0]["evidence"]["quote"] = "Alex"
        # "Alex" appears twice: this must not silently select the first occurrence.
        graph = assemble_report("r1", TEXT, self.p1, self.p2, ROOT / "schemas")
        self.assertTrue(any(x["reason"] == "ambiguous_quote" for x in graph["unresolved"]))
        self.assertFalse(any(n.get("local_id") == "alex" for n in graph["nodes"]))

    def test_inventory_issues_are_unresolved_not_expanded_into_graph(self):
        self.p2["event_inventory_issues"] = [{"issue": "A possible omitted event; do not insert automatically", "evidence": {"quote": "I sent nothing."}}]
        graph = assemble_report("r1", TEXT, self.p1, self.p2, ROOT / "schemas")
        self.assertEqual(len(graph["nodes"]), 7)
        self.assertTrue(any(x["reason"] == "pass2_cannot_rewrite_event_inventory" for x in graph["unresolved"]))

    def test_pass2_malformed_contract_is_audited_and_pass1_survives(self):
        self.p2["relations"][0]["extra"] = "not allowed"
        graph = assemble_report("r1", TEXT, self.p1, self.p2, ROOT / "schemas")
        self.assertGreaterEqual(len(graph["nodes"]), 1)
        self.assertTrue(any(x["stage"] == "pass2" and "schema" in x["reason"] for x in graph["unresolved"]))

    def test_duplicate_relation_local_ids_reject_all_ambiguous_relations(self):
        duplicate=dict(self.p2["relations"][0]); duplicate.update({"source_ref":"request1","target_ref":"payment_prop1","predicate_raw":"ALSO_REQUESTS"})
        self.p2["relations"].append(duplicate)
        graph=assemble_report("r1",TEXT,self.p1,self.p2,ROOT/"schemas")
        self.assertFalse(any(e["provenance"].get("source_local_id")==duplicate["local_id"] for e in graph["edges"]))
        self.assertEqual(sum(x["reason"]=="duplicate_relation_local_id_ambiguous" for x in graph["unresolved"]),2)

    def test_validate_span_enforces_offsets_and_types(self):
        from sskg_construction.evidence import validate_span
        self.assertTrue(validate_span("abc",{"quote":"b","start_char":1,"end_char":2}))
        for bad in ({"quote":"b","start_char":-1,"end_char":2},{"quote":"b","start_char":1,"end_char":9},
                    {"quote":"b","start_char":True,"end_char":2},{"quote":"b","start_char":1,"end_char":1}):
            self.assertFalse(validate_span("abc",bad))


if __name__ == "__main__": unittest.main()

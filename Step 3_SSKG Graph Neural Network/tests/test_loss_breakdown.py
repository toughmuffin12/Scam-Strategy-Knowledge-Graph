import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))

import loss_breakdown
import test_train_gnn
import train_gnn


def event(label, quote, start, **fields):
    return {"node_id": label, "node_class": "Event", "label": label, "modality": fields.get("modality", "actual"),
            "evidence": [{"quote": quote, "start_char": start, "end_char": start + len(quote)}]}


class MaskNarrativeTests(unittest.TestCase):
    def test_cuts_outcome_evidence_and_keeps_requests(self):
        narrative = "He asked me to pay by gift card. I paid $500 in gift cards. Then he vanished."
        nodes = [
            event("Caller asks for payment by gift card", "He asked me to pay by gift card.", 0,
                  modality="requested"),
            event("Narrator paid $500 in gift cards", "I paid $500 in gift cards.", 33),
        ]
        masked, removed = loss_breakdown.mask_narrative(narrative, nodes)
        self.assertEqual(removed, 1)
        self.assertEqual(masked, "He asked me to pay by gift card.   Then he vanished.")

    def test_finds_quote_when_offsets_are_wrong_and_merges_overlaps(self):
        narrative = "Paid 720 USD by Western Union. Sent the money."
        nodes = [event("Paid 720 USD", "Paid 720 USD by Western Union.", 5),  # wrong offset
                 event("Paid by Western Union", "720 USD by Western Union", 5)]
        masked, removed = loss_breakdown.mask_narrative(narrative, nodes)
        self.assertEqual(removed, 2)
        self.assertEqual(masked, "  Sent the money.")


class EndToEndTests(unittest.TestCase):
    def test_runs_on_synthetic_data(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            graphs, source, bbb = test_train_gnn.EndToEndTests.write_inputs(None, folder)
            records = folder / "records.jsonl"
            with records.open("w", encoding="utf-8") as out:
                for index in range(40):
                    quote = f"synthetic report {index}"
                    out.write(json.dumps({"report_id": str(1000 + index), "edges": [],
                                          "nodes": [event("Paid the seller", quote, 0)]}) + "\n")
            output = folder / "breakdown.json"
            with mock.patch.object(loss_breakdown, "MIN_TYPE_REPORTS", 5), \
                    mock.patch.object(loss_breakdown, "SOURCE_PATH", source), \
                    mock.patch.object(train_gnn, "MAX_EPOCHS", 3), \
                    mock.patch.object(sys, "argv", ["loss_breakdown.py", "--loss-csv", str(bbb), "--graphs", str(graphs),
                                                    "--records", str(records), "--repeats", "1",
                                                    "--output", str(output)]):
                loss_breakdown.main()
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(set(report["scores"]), set(loss_breakdown.MODELS))
            self.assertEqual(report["text_masking"]["evidence_spans_removed"], 40)
            within = report["scores"]["scam_type_only"]["auc_within_type"]
            self.assertEqual(set(within), {"Online Purchase", "Phishing"})
            for scores in within.values():
                self.assertAlmostEqual(scores["mean"], 0.5)  # one score per type


if __name__ == "__main__":
    unittest.main()

import json
import pathlib
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "sskg_pipeline"))
sys.path.insert(0, str(REPO / "scripts"))

import jsonschema
import run_dataset
from request_contract_v4 import build_request, load_schema, serialized_request_bytes
from validate_graph import validate_graph


class OfflineContractTests(unittest.TestCase):
    def test_initial_request_embeds_the_authoritative_schema(self):
        schema = load_schema(REPO / "schemas" / "stage_initial_v2.schema.json")
        prompt = (REPO / "prompts" / "initial_v4_4.txt").read_text(encoding="utf-8")
        request = build_request("Offline fixture only.", prompt, schema, model="gpt-4o-mini", max_tokens=4096)
        serialized = serialized_request_bytes(request, schema)
        self.assertEqual(json.loads(serialized)["model"], "gpt-4o-mini")

    def test_review_response_schema_and_rendered_prompt(self):
        schema = run_dataset.strict_review_schema()
        jsonschema.Draft202012Validator.check_schema(schema)
        narrative = "literal {{failed}} token in fixture"
        candidate = {"fixture": "literal {{report_id}} token"}
        rendered = run_dataset.review_prompt("fixture-1", narrative, candidate, False)
        self.assertIn(narrative, rendered)
        self.assertIn(json.dumps(candidate, ensure_ascii=False, separators=(",", ":")), rendered)
        self.assertIn("If candidate extraction failed=False", rendered)

    def test_sskg_schema_validator_loads_from_repository_schema(self):
        schema = json.loads((REPO / "schemas" / "sskg_graph_v1.schema.json").read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)
        empty_candidate = {
            "graph": {
                "report_id": "fixture-1",
                "narrative_sha256": "0" * 64,
                "schema_version": "sskg_graph_v1",
                "graph_status": "candidate",
            },
            "nodes": [],
            "edges": [],
        }
        self.assertEqual(validate_graph(empty_candidate, ""), [])


if __name__ == "__main__":
    unittest.main()

import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from model_adapters import make_client, request_parameters
from uncapped_usage import UncappedUsageLedger


class NoOutputCapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((HERE / "comparison_config.json").read_text(encoding="utf-8"))
        cls.schema_dir = ROOT / "schemas"

    def test_config_and_model_adapter_do_not_send_any_output_limit(self):
        generation = self.config["generation"]
        self.assertNotIn("max_completion_tokens", generation)
        self.assertNotIn("max_tokens", generation)
        for model in self.config["models_in_execution_order"]:
            params = request_parameters(model, generation, self.config["service_tier"])
            self.assertNotIn("max_completion_tokens", params)
            self.assertNotIn("max_tokens", params)
            self.assertFalse(params["max_completion_tokens_sent"])

    def test_final_serialized_chat_request_omits_token_limit_fields(self):
        model = self.config["models_in_execution_order"][0]
        client = make_client(model, self.config["generation"], None, self.config["service_tier"])
        body, _ = client.serialize_request(
            system="Return valid JSON.",
            user="Synthetic unrelated test report.",
            schema_dir=self.schema_dir,
            schema_file="joint_output.schema.json",
            schema_name="sskg_joint_extraction_v1",
        )
        self.assertNotIn("max_completion_tokens", body)
        self.assertNotIn("max_tokens", body)
        self.assertEqual(body["model"], model["api_model_id"])
        self.assertEqual(body["service_tier"], "default")
        self.assertEqual(body["reasoning_effort"], "medium")
        self.assertEqual(body["response_format"]["type"], "json_schema")

    def test_native_model_output_capacity_is_only_for_unknown_usage_accounting(self):
        model = self.config["models_in_execution_order"][0]
        params = request_parameters(model, self.config["generation"])
        self.assertEqual(params["cost_reserve_output_tokens"], model["max_output_tokens_documented"])
        self.assertFalse(params["max_completion_tokens_sent"])

    def test_actual_cost_uses_returned_cache_usage_and_official_rates(self):
        ledger = UncappedUsageLedger(8.0, 40.0, cached_input_usd_per_million=0.4,
                                    cache_write_30m_usd_per_million=10.0)
        reserve = ledger.reserve_attempt(100, 128000)
        ledger.settle(reserve, {
            "prompt_tokens": 10000,
            "completion_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 2000},
        })
        self.assertAlmostEqual(ledger.snapshot()["actual_cost_usd"], 0.0804)
        self.assertEqual(ledger.snapshot()["reserved_unknown_cost_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()

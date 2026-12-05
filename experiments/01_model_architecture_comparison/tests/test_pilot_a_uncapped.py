import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from uncapped_usage import UncappedUsageLedger


class UncappedUsageTests(unittest.TestCase):
    def test_no_global_attempt_or_spend_limit_is_enforced(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = UncappedUsageLedger(0.1, 0.5, pathlib.Path(td) / "usage.json")
            for _ in range(300):
                reserve = ledger.reserve_attempt(100, 100)
                ledger.settle(reserve, {"prompt_tokens": 1000, "completion_tokens": 500})
            state = ledger.snapshot()
            self.assertEqual(state["attempts"], 300)
            self.assertIsNone(state["spend_ceiling_usd"])
            self.assertIsNone(state["http_attempt_ceiling"])
            self.assertEqual(state["actual_cost_usd"], 0.105)
            self.assertEqual(json.loads((pathlib.Path(td) / "usage.json").read_text())["attempts"], 300)

    def test_unknown_usage_is_reserved_and_not_hidden(self):
        ledger = UncappedUsageLedger(0.1, 0.5)
        reserve = ledger.reserve_attempt(100, 100)
        ledger.settle(reserve, None)
        state = ledger.snapshot()
        self.assertEqual(state["unknown_usage_attempts"], 1)
        self.assertEqual(state["reserved_unknown_cost_usd"], reserve)


class FrozenPolicyTests(unittest.TestCase):
    def test_experiment_has_fixed_scope_and_bounded_per_call_retry_only(self):
        config = json.loads((HERE / "comparison_config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["design"]["logical_calls"], 120)
        self.assertEqual(config["generation"]["max_attempts_per_logical_call"], 2)
        self.assertIsNone(config["budget"]["proposed_total_spend_cap_usd"])
        self.assertIsNone(config["budget"]["proposed_total_attempt_cap"])
        self.assertFalse(config["budget"]["spending_cap_enabled"])
        self.assertFalse(config["budget"]["global_attempt_cap_enabled"])
        self.assertTrue(all(m["proposed_model_spend_cap_usd"] is None and
                            m["proposed_model_attempt_cap"] is None
                            for m in config["models_in_execution_order"]))


if __name__ == "__main__":
    unittest.main()

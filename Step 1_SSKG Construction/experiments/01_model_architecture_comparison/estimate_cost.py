"""Reproduce Pilot A token-based planning estimates from the frozen config."""
from __future__ import annotations
import json, pathlib
import argparse

HERE = pathlib.Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "comparison_config.json").read_text(encoding="utf-8"))


def estimate() -> dict:
    assumptions = CONFIG["budget"]["planning_usage_per_model"]
    model_rows = []
    for model in CONFIG["models_in_execution_order"]:
        rates = model["standard_prices_usd_per_million_tokens"]
        base = (assumptions["input_tokens"] * rates["input"] + assumptions["output_tokens"] * rates["output"]) / 1_000_000
        allowance = base * assumptions["retry_fraction"]
        model_rows.append({"model_key": model["model_key"], "model_id": model["api_model_id"],
            "generation_calls": assumptions["logical_calls"], "input_tokens": assumptions["input_tokens"],
            "output_tokens": assumptions["output_tokens"], "base_usd": round(base, 8),
            "retry_allowance_usd": round(allowance, 8), "planning_total_usd": round(base + allowance, 8),
            "proposed_model_cap_usd": model["proposed_model_spend_cap_usd"],
            "prices_usd_per_million_tokens": rates})
    result = {"version": "pilot_a_cost_estimate_v1_2_no_output_limit", "price_basis": "OpenAI Standard official model pages, checked 2026-12-04",
        "cached_input_discount_assumed": False, "batch_api_discount_assumed": False,
        "output_token_limit_parameter_sent": False,
        "planning_usage_is_not_an_upper_bound": True,
        "model_estimates": model_rows,
        "base_usd": round(sum(r["base_usd"] for r in model_rows), 8),
        "retry_allowance_usd": round(sum(r["retry_allowance_usd"] for r in model_rows), 8),
        "planning_total_usd": round(sum(r["planning_total_usd"] for r in model_rows), 8),
        "proposed_spend_cap_usd": None,
        "global_http_attempt_cap": None,
        "derived_http_attempts_if_every_logical_call_uses_retry": CONFIG["design"]["derived_http_attempt_ceiling_if_all_120_calls_use_the_second_attempt"],
        "estimate_is_quote": False, "spending_cap_configured_or_approved": False,
        "completion_guarantee": False}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()
    result = estimate()
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")

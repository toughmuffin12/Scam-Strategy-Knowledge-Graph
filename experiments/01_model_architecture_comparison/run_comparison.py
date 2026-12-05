"""Execution-gated crossed Pilot A runner. Default is offline dry-run; no model fallback."""
from __future__ import annotations
import argparse, csv, datetime, hashlib, json, os, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/pilot_001"))
from sskg_construction.llm_client import LLMCallError
from sskg_construction.pipeline import run_stage1, _write_json
from model_adapters import make_client
from freeze_manifest import verify_freeze
from run_pilot_a import load_inputs, inspect_actual_schema_calls
from uncapped_usage import UncappedUsageLedger

CONFIG_PATH = HERE / "comparison_config.json"
FROZEN_PATH = HERE / "frozen_manifest.json"
APPROVAL_TEMPLATE = HERE / "approval_template.json"


def verify_approval(path: pathlib.Path, frozen: dict, config: dict) -> dict:
    approval = json.loads(path.read_text(encoding="utf-8"))
    if approval.get("approved") is not True:
        raise ValueError("approval_not_true")
    if approval.get("frozen_manifest_sha256") != frozen.get("frozen_manifest_sha256"):
        raise ValueError("approval_frozen_manifest_mismatch")
    if approval.get("config_sha256") != frozen.get("config_sha256"):
        raise ValueError("approval_config_hash_mismatch")
    if approval.get("reference_annotations_sha256") != frozen["input_hashes"]["reference_annotations"]:
        raise ValueError("approval_reference_hash_mismatch")
    if approval.get("report_ids") != frozen.get("report_ids"):
        raise ValueError("approval_report_ids_mismatch")
    if approval.get("authorization_mode") != "uncapped_cumulative_spend_and_no_global_attempt_cap":
        raise ValueError("uncapped_authorization_record_required")
    if approval.get("cumulative_spend_cap_usd") is not None or approval.get("global_http_attempt_cap") is not None:
        raise ValueError("approval_must_not_add_cumulative_limits")
    if approval.get("per_model_spend_caps") is not None or approval.get("per_model_attempt_caps") is not None:
        raise ValueError("approval_must_not_add_model_limits")
    retry = approval.get("bounded_retry_policy", {})
    if retry.get("max_http_attempts_per_logical_call") != config["generation"]["max_attempts_per_logical_call"]:
        raise ValueError("approved_retry_policy_mismatch")
    if not approval.get("approval_record"):
        raise ValueError("approval_record_missing")
    return approval


def pre_request_write_check(out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    probe = out / ".write_preflight.tmp"
    probe.write_text("pilot-a-write-check\n", encoding="ascii")
    if probe.read_text(encoding="ascii") != "pilot-a-write-check\n":
        raise OSError("output_write_preflight_failed")
    probe.unlink()


def read_status(path: pathlib.Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"status": "missing", "reason": "status_file_unreadable_or_missing"}


def current_state(out: pathlib.Path, report_ids: list[str], models: list[dict]) -> dict:
    state = {}
    for model in models:
        model_root = out / model["model_key"]
        state[model["model_key"]] = {rid: {
            "joint": read_status(model_root / "joint" / rid / "stage1_status.json").get("status", "pending"),
            "two_pass": read_status(model_root / "two_pass" / rid / "stage1_status.json").get("status", "pending")
        } for rid in report_ids}
    return state


def save_run_status(path: pathlib.Path, status: str, frozen: dict, budget_states: dict,
                    reports: dict, models: dict, blocker=None) -> None:
    _write_json(path, {
        "version": "pilot_a_model_comparison_run_status_v1", "status": status,
        "frozen_manifest_sha256": frozen["frozen_manifest_sha256"],
        "reports": reports, "models": models, "budget_by_model": budget_states,
        "systemic_blocker": blocker, "paid_calls_authorized_by_file": True,
        "human_review_status": "pending", "semantic_validation_claim": False,
        "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()
    })


def run(args) -> dict:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    freeze_check = verify_freeze()
    if not freeze_check["passed"]:
        raise ValueError("frozen_inputs_or_code_changed:" + json.dumps(freeze_check, sort_keys=True))
    meta_path = ROOT / config["sample"]["selection_metadata"]
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    source = pathlib.Path(args.source) if args.source else pathlib.Path(metadata["source_path"])
    manifest = ROOT / config["sample"]["manifest"]
    _, rows, narratives = load_inputs(source, manifest, meta_path)
    report_ids = [r["report_id"] for r in rows]
    if report_ids != frozen["report_ids"]:
        raise ValueError("frozen_report_order_mismatch")
    if args.dry_run or not args.execute:
        return {"mode": "offline_dry_run_no_api_calls", "frozen_manifest_sha256": frozen["frozen_manifest_sha256"],
                "freeze_verification": freeze_check, "report_ids": report_ids,
                "configurations": config["model_comparison"], "logical_calls": config["design"]["logical_calls"],
                "derived_attempt_ceiling_if_every_call_uses_its_second_attempt": config["design"]["derived_http_attempt_ceiling_if_all_120_calls_use_the_second_attempt"],
                "spend_cap_usd": None, "global_attempt_cap": None,
                "output_token_limit_parameter": "omitted",
                "account_specific_model_access": "not_tested", "api_calls": 0}
    if not args.approval:
        raise ValueError("--execute requires an explicit approved manifest")
    approval = verify_approval(pathlib.Path(args.approval), frozen, config)
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("credentials_missing; no API request was sent")
    run_dir = ROOT / "outputs" / ("pilot_A_model_comparison_v1_2_uncapped_no_output_limit_" + frozen["frozen_manifest_sha256"][:16])
    pre_request_write_check(run_dir)
    approved_file = pathlib.Path(args.approval)
    _write_json(run_dir / "frozen_manifest.json", frozen)
    _write_json(run_dir / "approved_config.json", config)
    _write_json(run_dir / "approval_record.json", {
        "approval_sha256": hashlib.sha256(approved_file.read_bytes()).hexdigest(),
        "approved": True, "authorization_mode": approval["authorization_mode"],
        "cumulative_spend_cap_usd": None, "global_http_attempt_cap": None,
        "bounded_retry_policy": approval["bounded_retry_policy"],
        "approval_record": approval["approval_record"], "approval_time": approval.get("approval_time")
    })
    budget_guards = {}
    clients = {}
    for model in config["models_in_execution_order"]:
        key = model["model_key"]
        price = model["standard_prices_usd_per_million_tokens"]
        budget_guards[key] = UncappedUsageLedger(
            float(price["input"]), float(price["output"]), run_dir / key / "usage_state.json",
            cached_input_usd_per_million=price.get("cached_input"),
            cache_write_30m_usd_per_million=price.get("cache_write_30m"))
        clients[key] = make_client(model, config["generation"], budget_guards[key], config["service_tier"])
    reports = {rid: {m["model_key"]: {"joint": "pending", "two_pass": "pending"} for m in config["models_in_execution_order"]} for rid in report_ids}
    model_records = {m["model_key"]: {"status": "pending", "preflight": None, "failure": None} for m in config["models_in_execution_order"]}
    status_path = run_dir / "run_status.json"
    save_run_status(status_path, "prepared_pending", frozen, {k: b.snapshot() for k, b in budget_guards.items()}, reports, model_records)
    global_blocker = None
    try:
        for model in config["models_in_execution_order"]:
            key = model["model_key"]
            model_root = run_dir / key
            budget = budget_guards[key]
            if budget.unknown_attempts:
                model_records[key].update({"status": "stopped_unknown_prior_attempt", "failure": "usage_outcome_unknown"})
                continue
            model_records[key]["status"] = "running"
            model_runtime = {"model_candidate": model["api_model_id"],
                "max_completion_tokens": None,
                "reasoning_effort": model["reasoning_effort"]}
            model_stopped = False
            for i, row in enumerate(rows):
                rid = row["report_id"]
                for arm in ("joint", "two_pass"):
                    try:
                        graph = run_stage1(rid, narratives[rid], clients[key], ROOT, model_root, arm)
                        stage_path = model_root / arm / rid / "stage1_status.json"
                        stage_status = read_status(stage_path)
                        reports[rid][key][arm] = graph.get("status", stage_status.get("status", "failed"))
                        if i == 0:
                            preflight = inspect_actual_schema_calls(model_root, rid, model_runtime)
                            model_records[key]["preflight"] = preflight
                            _write_json(model_root / "provider_preflight_progress.json", preflight)
                            required_calls = [("joint", "stage1_joint")] if arm == "joint" else [("two_pass", "stage1_pass1"), ("two_pass", "stage1_pass2")]
                            needed = [x for x in preflight["schema_checks"] if (x["arm"], x["call"]) in required_calls]
                            if any(not x["passed"] for x in needed):
                                model_records[key].update({"status": "stopped_model_preflight_failed", "failure": "actual_extraction_schema_preflight_failed"})
                                model_stopped = True
                                break
                            if arm == "two_pass":
                                preflight.update({"completed": preflight["passed"], "frozen_manifest_sha256": frozen["frozen_manifest_sha256"],
                                                  "raw_responses_preserved": True, "reused_as_experiment_outputs": True})
                                _write_json(model_root / "provider_preflight_record.json", preflight)
                                if not preflight["passed"]:
                                    model_records[key].update({"status": "stopped_model_preflight_failed", "failure": "actual_extraction_schema_preflight_incomplete"})
                                    model_stopped = True
                                    break
                        if budget.unknown_attempts:
                            model_records[key].update({"status": "stopped_unknown_usage", "failure": {"report_id": rid, "arm": arm, "reason": "request_usage_unknown_reserved"}})
                            model_stopped = True
                            break
                        reason = str(stage_status.get("reason", ""))
                        if "credentials_missing" in reason or "HTTP 401" in reason or "HTTP 403" in reason:
                            global_blocker = {"model_key": key, "report_id": rid, "reason": "provider_authentication_failure"}
                            model_records[key].update({"status": "stopped_global_auth_failure", "failure": global_blocker})
                            raise RuntimeError("global_auth_failure")
                        if "approved_" in reason:
                            global_blocker = {"model_key": key, "report_id": rid, "reason": reason}
                            model_records[key].update({"status": "stopped_approved_limit", "failure": global_blocker})
                            raise RuntimeError("approved_limit_reached")
                        if "unknown_after_transport_failure" in reason:
                            model_records[key].update({"status": "stopped_unknown_request", "failure": {"report_id": rid, "arm": arm, "reason": reason}})
                            model_stopped = True
                            break
                        save_run_status(status_path, "running", frozen, {k: b.snapshot() for k, b in budget_guards.items()}, reports, model_records)
                    except Exception as exc:
                        reason = str(exc)
                        if isinstance(exc, LLMCallError) and "unknown_after_transport_failure" in exc.status:
                            model_records[key].update({"status": "stopped_unknown_request", "failure": {"report_id": rid, "arm": arm, "reason": exc.status}})
                            model_stopped = True
                            break
                        if isinstance(exc, LLMCallError) and exc.status.startswith("approved_"):
                            global_blocker = {"model_key": key, "report_id": rid, "arm": arm, "reason": exc.status}
                            raise RuntimeError("approved_limit_reached") from exc
                        reports[rid][key][arm] = {"status": "failed", "error_type": type(exc).__name__, "detail": reason}
                        save_run_status(status_path, "running", frozen, {k: b.snapshot() for k, b in budget_guards.items()}, reports, model_records)
                        continue
                if model_stopped:
                    break
            if model_records[key]["status"] == "running":
                model_records[key]["status"] = "completed" if all(reports[rid][key][a] == "complete" for rid in report_ids for a in ("joint", "two_pass")) else "completed_with_report_failures"
            save_run_status(status_path, "running", frozen, {k: b.snapshot() for k, b in budget_guards.items()}, reports, model_records, global_blocker)
            if global_blocker:
                break
        final = "completed" if all(v["status"] == "completed" for v in model_records.values()) else "completed_with_model_or_report_failures"
        if global_blocker:
            final = "stopped_at_global_limit_or_auth_blocker"
        save_run_status(status_path, final, frozen, {k: b.snapshot() for k, b in budget_guards.items()}, reports, model_records, global_blocker)
    except Exception as exc:
        global_blocker = global_blocker or {"failure_type": type(exc).__name__, "detail": str(exc)}
        save_run_status(status_path, "stopped", frozen, {k: b.snapshot() for k, b in budget_guards.items()}, reports, model_records, global_blocker)
        raise
    return {"run_directory": str(run_dir), "status": read_status(status_path).get("status"), "model_status": model_records,
            "budget_by_model": {k: b.snapshot() for k, b in budget_guards.items()}, "api_calls_made_by_this_invocation": "see per-stage request ledgers"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=pathlib.Path)
    parser.add_argument("--approval", type=pathlib.Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

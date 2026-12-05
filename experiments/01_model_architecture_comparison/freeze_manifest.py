"""Freeze and verify offline inputs/code/configuration for the crossed Pilot A design."""
from __future__ import annotations
import argparse, csv, hashlib, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
CONFIG_PATH = HERE / "comparison_config.json"
sys.path.insert(0, str(ROOT / "src"))
from sskg_construction.pilot_control import validate_reference_csv
from sskg_construction.schema_io import provider_strict_schema


def sha_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def static_validate(config: dict) -> dict:
    models = config["models_in_execution_order"]
    if len(models) != 4 or len({m["api_model_id"] for m in models}) != 4:
        raise ValueError("four_distinct_model_ids_required")
    if len(config["model_comparison"]) != 8:
        raise ValueError("eight_crossed_configurations_required")
    if config["design"]["logical_calls"] != 120 or config["design"]["target_graphs"] != 80:
        raise ValueError("crossed_design_counts_invalid")
    if "max_completion_tokens" in config["generation"] or "max_tokens" in config["generation"]:
        raise ValueError("v1_2_must_not_set_a_request_output_token_limit")
    if config["budget"]["proposed_total_spend_cap_usd"] is not None or config["budget"]["proposed_total_attempt_cap"] is not None:
        raise ValueError("uncapped_revision_must_not_define_cumulative_caps")
    if any(m["proposed_model_spend_cap_usd"] is not None or m["proposed_model_attempt_cap"] is not None for m in models):
        raise ValueError("uncapped_revision_must_not_define_model_caps")
    derived = config["design"]["logical_calls"] * config["generation"]["max_attempts_per_logical_call"]
    if config["design"].get("derived_http_attempt_ceiling_if_all_120_calls_use_the_second_attempt") != derived:
        raise ValueError("derived_attempt_count_mismatch")
    for name in ("joint_output.schema.json", "pass1_output.schema.json", "pass2_output.schema.json"):
        provider_strict_schema(ROOT / "schemas", name)
    for model in models:
        if model["reasoning_capable"] and model["reasoning_effort"] != "medium":
            raise ValueError("reasoning_model_effort_mismatch:" + model["model_key"])
        if not model["reasoning_capable"] and model["reasoning_effort"] is not None:
            raise ValueError("non_reasoning_model_effort_must_be_omitted:" + model["model_key"])
    return {"passed": True, "provider_schemas_compiled": ["joint_output.schema.json", "pass1_output.schema.json", "pass2_output.schema.json"],
            "configuration_cells": len(config["model_comparison"]), "api_calls": 0,
            "cumulative_spend_cap_enforced": False, "global_attempt_cap_enforced": False,
            "account_specific_model_access": "not_tested"}


def controlled_files(config: dict) -> list[pathlib.Path]:
    paths = [CONFIG_PATH, HERE / "model_adapters.py", HERE / "standard_client.py", HERE / "uncapped_usage.py", HERE / "run_comparison.py", HERE / "freeze_manifest.py",
             HERE / "prepare_evaluation_templates.py", HERE / "estimate_cost.py", HERE / "cost_estimate.json", HERE / "README.md",
             HERE / "MODEL_AND_PRICING_VERIFICATION.md", HERE / "COST_ESTIMATE.md",
             HERE / "PILOT_A_MODEL_COMPARISON_PREPARATION_REPORT.md", HERE / "REGRESSION_TEST_RESULTS.md",
             HERE / "tests/test_pilot_a_uncapped.py",
             HERE / "tests/test_pilot_a_no_output_cap.py",
             HERE / "evaluation_key_internal.json", HERE / "authorization_amendment.json",
             ROOT / "experiments/pilot_001/run_pilot_a.py", ROOT / "experiments/pilot_001/evaluate_pilot_a.py",
             ROOT / "experiments/pilot_001/evaluate_pilot_a_bidirectional.py", ROOT / "requirements.txt"]
    paths += sorted((ROOT / "prompts").glob("*.txt"))
    paths += sorted((ROOT / "schemas").glob("*.json"))
    paths += sorted((ROOT / "src/sskg_construction").glob("*.py"))
    paths += sorted((ROOT / "tests").glob("test_*.py"))
    template_dir = HERE / "evaluation_templates"
    if template_dir.exists():
        paths += [p for p in template_dir.rglob("*") if p.is_file()]
    return sorted({p.resolve() for p in paths})


def create_freeze(source: pathlib.Path | None = None) -> dict:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    static_result = static_validate(config)
    sample_manifest = ROOT / "experiments/pilot_001/manifest.csv"
    metadata_path = ROOT / "experiments/pilot_001/selection_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sample_source = pathlib.Path(source or metadata["source_path"])
    if not sample_source.exists():
        raise FileNotFoundError("authoritative_sample_source_missing")
    if sha_file(sample_source) != metadata["source_sha256"]:
        raise ValueError("sample_source_hash_mismatch")
    if sha_file(sample_manifest) != metadata["manifest_sha256"]:
        raise ValueError("sample_manifest_hash_mismatch")
    with sample_manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    report_ids = [r["report_id"] for r in rows]
    if len(report_ids) != 10 or len(set(report_ids)) != 10:
        raise ValueError("pilot_a_manifest_must_have_ten_unique_reports")
    records = {}
    for line_no, line in enumerate(sample_source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        rid = str(obj["scam_id"])
        if rid in report_ids:
            records.setdefault(rid, []).append((line_no, obj["narrative"]))
    if any(len(records.get(rid, [])) != 1 for rid in report_ids):
        raise ValueError("sample_report_id_missing_or_ambiguous")
    narratives = {rid: records[rid][0][1] for rid in report_ids}
    for row in rows:
        rid = row["report_id"]
        expected_key = f"{sample_source.name}:{records[rid][0][0]}"
        if row.get("source_row_key") != expected_key:
            raise ValueError("source_row_key_mismatch:" + rid)
        if hashlib.sha256(narratives[rid].encode("utf-8")).hexdigest() != row["narrative_sha256"]:
            raise ValueError("narrative_hash_mismatch:" + rid)
    reference = ROOT / config["sample"]["reference_file"]
    reference_sha = validate_reference_csv(reference, report_ids, narratives)
    reference_freeze = ROOT / "experiments/pilot_a/REFERENCE_FREEZE_MANIFEST.json"
    if not reference_freeze.exists():
        raise FileNotFoundError("reference_freeze_manifest_missing")
    files = controlled_files(config)
    file_hashes = {p.relative_to(ROOT).as_posix(): sha_file(p) for p in files}
    input_hashes = {
        "sample_source": sha_file(sample_source), "sample_manifest": sha_file(sample_manifest),
        "selection_metadata": sha_file(metadata_path), "reference_annotations": reference_sha,
        "reference_freeze_manifest": sha_file(reference_freeze)
    }
    payload = {
        "version": "frozen_pilot_a_model_comparison_manifest_v1.2_uncapped_no_output_limit",
        "experiment_id": config["experiment_id"],
        "created_utc_date": "2026-12-04",
        "report_ids": report_ids,
        "reference_counts": {"events": 170, "relations": 133, "total": 303},
        "reference_characterization": config["sample"]["reference_characterization"],
        "config_sha256": sha_file(CONFIG_PATH),
        "input_hashes": input_hashes,
        "controlled_artifact_hashes": file_hashes,
        "static_validation": static_result,
        "model_access_status": "public_documentation_checked; researcher approved actual-call preflight; account-specific access not yet tested",
        "paid_calls_made": 0
    }
    payload["frozen_manifest_sha256"] = canonical_hash(payload)
    out = HERE / "frozen_manifest.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    approval = {
        "approved": False,
        "approval_time": None,
        "frozen_manifest_sha256": payload["frozen_manifest_sha256"],
        "config_sha256": payload["config_sha256"],
        "reference_annotations_path": str(reference.resolve()),
        "reference_annotations_sha256": reference_sha,
        "report_ids": report_ids,
        "authorization_mode": "uncapped_cumulative_spend_and_no_global_attempt_cap",
        "cumulative_spend_cap_usd": None,
        "global_http_attempt_cap": None,
        "per_model_spend_caps": None,
        "per_model_attempt_caps": None,
        "bounded_retry_policy": {"max_http_attempts_per_logical_call": 2, "transient_statuses": [429, 500, 502, 503, 504], "transport_timeouts_retried": False},
        "approval_record": None
    }
    (HERE / "approval_template.json").write_text(json.dumps(approval, indent=2) + "\n", encoding="utf-8")
    hash_manifest = {"version": "pilot_a_model_comparison_hash_manifest_v1", "frozen_manifest_sha256": payload["frozen_manifest_sha256"],
                     "inputs": input_hashes, "controlled_artifact_hashes": file_hashes}
    (HERE / "hash_manifest.json").write_text(json.dumps(hash_manifest, indent=2) + "\n", encoding="utf-8")
    return payload


def verify_freeze() -> dict:
    frozen_path = HERE / "frozen_manifest.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    claimed_hash = frozen.get("frozen_manifest_sha256")
    unsigned = {k: v for k, v in frozen.items() if k != "frozen_manifest_sha256"}
    frozen_hash_ok = canonical_hash(unsigned) == claimed_hash
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config_hash_ok = sha_file(CONFIG_PATH) == frozen["config_sha256"]
    artifact_results = {name: (ROOT / name).exists() and sha_file(ROOT / name) == digest
                        for name, digest in frozen["controlled_artifact_hashes"].items()}
    meta = json.loads((ROOT / "experiments/pilot_001/selection_metadata.json").read_text(encoding="utf-8"))
    input_paths = {
        "sample_source": pathlib.Path(meta["source_path"]),
        "sample_manifest": ROOT / "experiments/pilot_001/manifest.csv",
        "selection_metadata": ROOT / "experiments/pilot_001/selection_metadata.json",
        "reference_annotations": ROOT / config["sample"]["reference_file"],
        "reference_freeze_manifest": ROOT / "experiments/pilot_a/REFERENCE_FREEZE_MANIFEST.json"
    }
    input_results = {key: path.exists() and sha_file(path) == frozen["input_hashes"][key] for key, path in input_paths.items()}
    return {"passed": frozen_hash_ok and config_hash_ok and all(artifact_results.values()) and all(input_results.values()),
            "frozen_manifest_hash_match": frozen_hash_ok, "config_hash_match": config_hash_ok,
            "artifact_checks": artifact_results, "input_checks": input_results,
            "frozen_manifest_sha256": frozen["frozen_manifest_sha256"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=pathlib.Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = verify_freeze() if args.verify else create_freeze(args.source)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

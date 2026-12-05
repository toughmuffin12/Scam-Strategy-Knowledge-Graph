"""Create blank paired review templates for all eight model-architecture cells."""
from __future__ import annotations
import argparse, csv, json, pathlib, random, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
CONFIG = pathlib.Path(__file__).with_name("comparison_config.json")
sys.path.insert(0, str(ROOT / "experiments/pilot_001"))
from evaluate_pilot_a import read

REFERENCE_FIELDS = (
    "report_id", "blinded_configuration_id", "ref_item_id", "kind",
    "prediction_item_id", "match_type", "assertion_supported", "actor_correct",
    "realization_correct", "modality_correct", "polarity_correct", "epistemic_source_correct",
    "semantic_arguments_complete", "relation_meaning_correct", "direction_correct",
    "endpoints_correct", "evidence_localization_correct", "reviewer_note"
)
PAIRED_FIELDS = (
    "report_id", "blinded_model_pair_id", "blinded_view_a_id", "blinded_view_b_id",
    "view_a_event_precision", "view_a_event_recall", "view_b_event_precision", "view_b_event_recall",
    "view_a_relation_precision", "view_a_relation_recall", "view_b_relation_precision", "view_b_relation_recall",
    "view_a_status", "view_b_status", "case_level_difference_note"
)
PREDICTION_FIELDS = (
    "report_id", "blinded_configuration_id", "prediction_item_id", "prediction_kind",
    "assertion_supported", "actor_correct", "source_correct", "realization_correct", "modality_correct",
    "polarity_correct", "semantic_arguments_correct", "relation_meaning_correct", "direction_correct",
    "endpoints_correct", "evidence_localization_correct", "duplicate_or_fragmentation",
    "matched_ref_item_ids", "reviewer_note"
)


def write_csv(path, fields, rows):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare(reference_path, manifest_path, output_dir):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    refs = read(reference_path)
    with pathlib.Path(manifest_path).open(encoding="utf-8-sig", newline="") as f:
        report_ids = [r["report_id"] for r in csv.DictReader(f)]
    cells = config["model_comparison"]
    rng = random.Random(config["blinded_review"]["seed"])
    shuffled_cells = list(cells)
    rng.shuffle(shuffled_cells)
    blind_ids = {cell["configuration_id"]: f"blind_cfg_{i:02d}" for i, cell in enumerate(shuffled_cells, 1)}
    models = [m["model_key"] for m in config["models_in_execution_order"]]
    paired = []
    for model_key in models:
        a = blind_ids[f"{model_key}__joint"]
        b = blind_ids[f"{model_key}__two_pass"]
        if rng.choice([False, True]):
            a, b = b, a
        paired.append({"model_key": model_key, "pair": [a, b]})
    rng.shuffle(paired)
    pair_ids = {row["model_key"]: f"blind_pair_{i:02d}" for i, row in enumerate(paired, 1)}
    pair_order = {row["model_key"]: row["pair"] for row in paired}
    match_rows = []
    for ref in refs:
        for cell in cells:
            match_rows.append({**{k: "" for k in REFERENCE_FIELDS},
                "report_id": ref["report_id"], "blinded_configuration_id": blind_ids[cell["configuration_id"]],
                "ref_item_id": ref["ref_item_id"], "kind": ref["kind"]})
    prediction_rows = []  # Blank header-only template until approved outputs exist.
    paired_rows = []
    for rid in report_ids:
        for model_key in sorted(models, key=lambda x: pair_ids[x]):
            a, b = pair_order[model_key]
            paired_rows.append({**{k: "" for k in PAIRED_FIELDS}, "report_id": rid,
                "blinded_model_pair_id": pair_ids[model_key], "blinded_view_a_id": a, "blinded_view_b_id": b})
    out = pathlib.Path(output_dir)
    write_csv(out / "reference_match_template.csv", REFERENCE_FIELDS, match_rows)
    write_csv(out / "prediction_review_template.csv", PREDICTION_FIELDS, prediction_rows)
    write_csv(out / "paired_case_template.csv", PAIRED_FIELDS, paired_rows)
    codebook = {"version": "pilot_a_blind_codebook_v1", "seed": config["blinded_review"]["seed"],
        "do_not_share_with_reviewers": True,
        "configuration_mapping": {blind_ids[cell["configuration_id"]]: cell for cell in cells},
        "paired_comparison_mapping": {pair_ids[key]: {"model_key": key,
            "view_a_configuration_id": next(cfg for cfg, blind in blind_ids.items() if blind == pair_order[key][0]),
            "view_b_configuration_id": next(cfg for cfg, blind in blind_ids.items() if blind == pair_order[key][1])}
            for key in models}}
    (HERE / "evaluation_key_internal.json").write_text(json.dumps(codebook, indent=2) + "\n", encoding="utf-8")
    return {"reference_items": len(refs), "configurations": len(cells),
            "reference_match_rows": len(match_rows), "prediction_template_rows": 0,
            "prediction_template_header_only": True, "paired_case_rows": len(paired_rows),
            "blinded_configuration_ids": sorted(set(blind_ids.values())),
            "internal_codebook_path": str((HERE / "evaluation_key_internal.json").resolve()),
            "codebook_is_for_internal_use_only": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--references", type=pathlib.Path, default=ROOT / "references/pilot_a_annotations.csv")
    parser.add_argument("--manifest", type=pathlib.Path, default=ROOT / "experiments/pilot_001/manifest.csv")
    parser.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path(__file__).with_name("evaluation_templates"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.references, args.manifest, args.output_dir), indent=2))


if __name__ == "__main__":
    main()

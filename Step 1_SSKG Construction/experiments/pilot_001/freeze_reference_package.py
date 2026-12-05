"""Import and mechanically freeze the researcher-accepted Pilot A reference package.

This utility is offline-only. It preserves the ZIP members byte-for-byte, verifies
them against their included manifest and the frozen Pilot A sample, and writes a
separate provenance record. It never sends references to an extraction model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pathlib
import shutil
import sys
import zipfile
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from sskg_construction.pilot_control import validate_reference_csv  # noqa: E402

DEFAULT_ZIP = pathlib.Path("SSKG_Pilot_A_Reference_Draft.zip")
IMPORT_DIR = ROOT / "experiments/pilot_a/reference_annotation/imported_source_package"
FROZEN_DIR = ROOT / "experiments/pilot_a/reference_annotation/frozen_v1"
CANONICAL_CSV = ROOT / "references/pilot_a_annotations.csv"
JSON_COPY = FROZEN_DIR / "pilot_a_annotations.json"
CSV_COPY = FROZEN_DIR / "pilot_a_annotations.csv"
MANIFEST_OUT = ROOT / "experiments/pilot_a/REFERENCE_FREEZE_MANIFEST.json"
EXPECTED_IDS = ["395918", "1063136", "329894", "211509", "817746", "962349", "563227", "950555", "557279", "863563"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_immutable(path: pathlib.Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"refusing_to_overwrite_different_artifact:{path}")
        return
    path.write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=pathlib.Path, default=DEFAULT_ZIP)
    parser.add_argument("--source", type=pathlib.Path)
    parser.add_argument("--manifest", type=pathlib.Path, default=ROOT / "experiments/pilot_001/manifest.csv")
    parser.add_argument("--metadata", type=pathlib.Path, default=ROOT / "experiments/pilot_001/selection_metadata.json")
    args = parser.parse_args()

    zip_bytes = args.zip.read_bytes()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    source = args.source or pathlib.Path(metadata["source_path"])
    manifest_bytes = args.manifest.read_bytes()
    selection_rows = list(csv.DictReader(io.StringIO(manifest_bytes.decode("utf-8-sig"))))
    if [x["report_id"] for x in selection_rows] != EXPECTED_IDS:
        raise ValueError("pilot_a_sample_order_or_id_mismatch")
    if sha(source.read_bytes()) != metadata["source_sha256"] or sha(manifest_bytes) != metadata["manifest_sha256"]:
        raise ValueError("pilot_a_source_or_manifest_hash_mismatch")

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        members = {i.filename: archive.read(i.filename) for i in archive.infolist() if not i.is_dir()}
    hash_member = next((n for n in members if n.endswith("/SHA256_MANIFEST.json")), None)
    if not hash_member:
        raise ValueError("package_sha256_manifest_missing")
    expected_hashes = json.loads(members[hash_member].decode("utf-8"))
    package_prefix = hash_member.rsplit("/", 1)[0] + "/"
    package_hash_results = {}
    for name, expected in expected_hashes.items():
        member = package_prefix + name
        if member not in members:
            raise ValueError(f"package_member_missing:{member}")
        actual = sha(members[member])
        package_hash_results[name] = {"expected": expected, "actual": actual, "matches": expected == actual}
        if actual != expected:
            raise ValueError(f"package_member_hash_mismatch:{name}")

    csv_member = next(n for n in members if n.endswith("pilot_a_annotations_DRAFT.csv"))
    json_member = next(n for n in members if n.endswith("pilot_a_annotations_DRAFT.json"))
    narrative_member = next(n for n in members if n.endswith("PILOT_A_RAW_NARRATIVES.jsonl"))
    csv_data, json_data, narrative_data = members[csv_member], members[json_member], members[narrative_member]
    payload = json.loads(json_data.decode("utf-8"))
    json_rows = payload.get("annotations")
    csv_rows = list(csv.DictReader(io.StringIO(csv_data.decode("utf-8-sig"))))
    if not isinstance(json_rows, list) or len(json_rows) != len(csv_rows):
        raise ValueError("csv_json_reference_row_count_mismatch")
    normalized_json_rows = [{k: str(v) for k, v in row.items()} for row in json_rows]
    if normalized_json_rows != csv_rows:
        raise ValueError("csv_json_reference_content_mismatch")

    packaged_narratives = {}
    for line in narrative_data.decode("utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            rid = str(item.get("report_id", item.get("scam_id", "")))
            if not rid or rid in packaged_narratives:
                raise ValueError("packaged_narrative_id_missing_or_duplicate")
            packaged_narratives[rid] = item["narrative"]
    if list(packaged_narratives) != EXPECTED_IDS:
        raise ValueError("packaged_narrative_ids_or_order_mismatch")

    source_records = {}
    for line_number, line in enumerate(source.read_bytes().decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        rid = str(item["scam_id"])
        if rid in EXPECTED_IDS:
            source_records.setdefault(rid, []).append((line_number, item["narrative"]))
    narrative_results = {}
    narratives = {}
    for row in selection_rows:
        rid = row["report_id"]
        matches = source_records.get(rid, [])
        if len(matches) != 1:
            raise ValueError(f"source_narrative_id_not_unique:{rid}")
        line_number, narrative = matches[0]
        if row["source_row_key"] != f"{source.name}:{line_number}":
            raise ValueError(f"source_row_key_mismatch:{rid}")
        if sha(narrative.encode("utf-8")) != row["narrative_sha256"]:
            raise ValueError(f"manifest_narrative_hash_mismatch:{rid}")
        if narrative != packaged_narratives[rid]:
            raise ValueError(f"packaged_narrative_mismatch:{rid}")
        narratives[rid] = narrative
        narrative_results[rid] = {"source_row_key": row["source_row_key"], "sha256": sha(narrative.encode("utf-8")), "characters": len(narrative), "package_equals_source": True}

    item_ids: set[tuple[str, str]] = set()
    events_by_report = {rid: set() for rid in EXPECTED_IDS}
    row_counts = Counter()
    valid_spans = 0
    nonunique_quote_counts = 0
    for row in csv_rows:
        rid = row["report_id"]
        if rid not in narratives:
            raise ValueError(f"annotation_has_unexpected_report:{rid}")
        compound_id = (rid, row["ref_item_id"])
        if not row["ref_item_id"] or compound_id in item_ids:
            raise ValueError(f"annotation_id_missing_or_duplicate:{rid}:{row.get('ref_item_id')}")
        item_ids.add(compound_id)
        row_counts[row["kind"]] += 1
        quote = row["evidence_quote"]
        start, end = int(row["start_char"]), int(row["end_char"])
        text = narratives[rid]
        if row["offset_unit"] != "unicode_codepoint" or start < 0 or end <= start or text[start:end] != quote:
            raise ValueError(f"reference_evidence_span_invalid:{rid}:{row['ref_item_id']}")
        valid_spans += 1
        if text.count(quote) > 1:
            nonunique_quote_counts += 1
        if row["kind"] == "event":
            events_by_report[rid].add(row["ref_item_id"])
    if row_counts != Counter({"event": 170, "relation": 133}) or len(csv_rows) != 303:
        raise ValueError(f"reference_counts_unexpected:{dict(row_counts)}")
    for row in csv_rows:
        if row["kind"] == "relation":
            rid = row["report_id"]
            if row["source_ref_item_id"] not in events_by_report[rid] or row["target_ref_item_id"] not in events_by_report[rid]:
                raise ValueError(f"relation_endpoint_invalid:{rid}:{row['ref_item_id']}")
    if any(not events_by_report[rid] for rid in EXPECTED_IDS):
        raise ValueError("report_without_event_reference")

    csv_hash = sha(csv_data)
    json_hash = sha(json_data)
    # Run the production compatibility gate against the canonical evaluator input.
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    write_immutable(IMPORT_DIR / "source_package.zip", zip_bytes)
    for name, data in members.items():
        relative = name[len(package_prefix):] if name.startswith(package_prefix) else name
        write_immutable(IMPORT_DIR / relative, data)
    write_immutable(CSV_COPY, csv_data)
    write_immutable(JSON_COPY, json_data)

    if CANONICAL_CSV.exists() and CANONICAL_CSV.read_bytes() != csv_data:
        blank_backup = ROOT / "references/pilot_a_annotations.empty_template.pre_freeze.csv"
        write_immutable(blank_backup, CANONICAL_CSV.read_bytes())
        CANONICAL_CSV.write_bytes(csv_data)
    else:
        write_immutable(CANONICAL_CSV, csv_data)
    result_hash = validate_reference_csv(CANONICAL_CSV, EXPECTED_IDS, narratives)
    if result_hash != csv_hash:
        raise ValueError("production_reference_gate_hash_mismatch")

    report = {
        "version": "pilot_a_reference_freeze_v1",
        "acceptance_status": "researcher_accepted_per_current_task_instruction",
        "reference_characterization": "researcher-accepted, LLM-assisted reference annotations; not an independently human-annotated gold standard",
        "freeze_date": "2026-12-04",
        "source_package_path": str(args.zip.resolve()),
        "source_package_sha256": sha(zip_bytes),
        "source_package_embedded_annotation_status": payload.get("annotation_status"),
        "source_package_label_note": "The source archive name and embedded annotation_status use draft/pending language. The current researcher task instruction explicitly states that the candidate references are accepted. That instruction is recorded as the acceptance authority; source ZIP/member bytes and their original labels remain unchanged.",
        "source_package_internal_hash_results": package_hash_results,
        "imported_package_directory": str(IMPORT_DIR.relative_to(ROOT).as_posix()),
        "sample_manifest_path": str(args.manifest.relative_to(ROOT).as_posix()),
        "sample_manifest_sha256": sha(manifest_bytes),
        "source_dataset_path": str(source.resolve()),
        "source_dataset_sha256": sha(source.read_bytes()),
        "report_ids_in_frozen_order": EXPECTED_IDS,
        "narratives": narrative_results,
        "reference_counts": {"events": row_counts["event"], "relations": row_counts["relation"], "total": len(csv_rows)},
        "reference_id_uniqueness": {"unique_report_item_pairs": len(item_ids), "duplicate_pairs": 0, "scope": "unique within report; report_id + ref_item_id is the composite key"},
        "evidence": {"valid_exact_offset_spans": valid_spans, "total_spans": len(csv_rows), "invalid_spans": 0, "offset_unit": "unicode_codepoint", "start": "0-based inclusive", "end": "0-based exclusive", "source_version": "unchanged narrative string in verified source sample", "quotes_with_multiple_text_occurrences": nonunique_quote_counts},
        "relation_endpoints": {"valid": row_counts["relation"], "invalid": 0, "endpoint_type": "reference event IDs"},
        "csv_json_row_equivalence": True,
        "production_evaluator_validator": "passed",
        "production_reference_path": str(CANONICAL_CSV.relative_to(ROOT).as_posix()),
        "frozen_reference_hashes": {"csv_sha256": csv_hash, "json_sha256": json_hash},
        "extraction_independence": "run_stage1 receives only report_id and narrative; no reference path or annotation rows are passed to extraction prompts",
        "semantic_quality_status": "accepted as reference by researcher; semantic disagreements remain possible and must be reported in future adjudication",
    }
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes=(json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if MANIFEST_OUT.exists() and MANIFEST_OUT.read_bytes()!=manifest_bytes:
        write_immutable(MANIFEST_OUT.with_name("REFERENCE_FREEZE_MANIFEST.pre_source_status_note.json"),MANIFEST_OUT.read_bytes())
    MANIFEST_OUT.write_bytes(manifest_bytes)
    frozen_manifest=FROZEN_DIR / "REFERENCE_FREEZE_MANIFEST.json"
    if frozen_manifest.exists() and frozen_manifest.read_bytes()!=manifest_bytes:
        write_immutable(FROZEN_DIR / "REFERENCE_FREEZE_MANIFEST.pre_source_status_note.json",frozen_manifest.read_bytes())
    frozen_manifest.write_bytes(manifest_bytes)
    print(json.dumps({"status": "frozen_offline", "manifest": str(MANIFEST_OUT), "counts": report["reference_counts"], "csv_sha256": csv_hash, "json_sha256": json_hash, "sample_ids": EXPECTED_IDS, "api_calls": 0}, indent=2))


if __name__ == "__main__":
    main()

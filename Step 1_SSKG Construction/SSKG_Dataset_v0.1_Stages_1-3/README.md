# Dataset v0.1 — Stage 1–3 outputs

This directory contains the three construction-stage outputs for the frozen 625-report study sample. The repository is private and intended for the project team. No original narrative files are included. Graph and definition artifacts can contain short evidence quotations and report-derived identifiers; do not redistribute this package outside the authorized team.

## Contents

- `stage1_raw_graphs/`: 625 Stage 1 raw Event-centric graph outputs, copied unchanged and verified against the frozen dataset manifest.
- `stage2/semantic_definitions.json`: merged Stage 2 semantic definitions, contexts, and rejected-definition records. Parsed batch outputs and integrity/rejection audits are included under `stage2/`.
- `stage3_canonicalized_graphs/`: 625 Stage 3 canonicalized graph snapshots, copied unchanged from the pre-refinement snapshots and verified against the frozen manifest.
- `stage3/`: canonical registry, vocabulary, normalization audit, and parsed batch decision outputs.
- `manifests/`: the 625-report dataset manifest with narrative and graph hashes; source narratives are not bundled.
- `provenance/`: frozen generation configuration, run manifest, and API usage summary.
- `processing_summary.json`: counts and processing notes.
- `checksums.sha256`: SHA-256 for each copied source/output artifact and the processing summary. This file does not hash itself.

## Scope and interpretation

The sample contains 10 Pilot B development reports and 615 additional reports. Stage 1, Stage 2, and Stage 3 are automated construction outputs, not human-verified factual graphs. Stage 2 definitions and Stage 3 canonical mappings are proposed machine-generated semantic results. Stage 3 snapshots precede Stage 4 refinement. The 625 Stage 4 final graphs are already stored separately in the sibling `SSKG_Dataset_v0.1_Final_Graphs/` folder and are not duplicated here.

Stage 1 JSON files are the graph outputs, not the full raw narratives or raw provider responses. Batch files are parsed results; exact prompts, raw model responses, and API request logs remain in the private project workspace and are not part of this export.

## Verification

The exporter matched all 625 Stage 1 and Stage 3 graph hashes to `dataset_manifest_625.csv`, verified 625 unique report IDs, checked the aggregate definition/mapping counts, and generated a SHA-256 manifest. Recompute hashes with `Get-FileHash -Algorithm SHA256` or `sha256sum -c checksums.sha256` from this directory (PowerShell users can use the `checksums.sha256` values as the reference).

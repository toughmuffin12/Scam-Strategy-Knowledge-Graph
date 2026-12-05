from __future__ import annotations
import argparse, csv, hashlib, json, random, sys
from pathlib import Path

def sha(data: bytes) -> str: return hashlib.sha256(data).hexdigest()

def prepare(source: Path, out: Path, seed: int = 2027, size: int = 10) -> dict:
    raw = source.read_bytes()
    records = []
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip(): continue
        row = json.loads(line)
        # Deliberately use only report ID and original narrative; never read tactic/outcome labels.
        records.append({"report_id": str(row["scam_id"]), "source_line": line_no, "narrative": row["narrative"]})
    ids = [x["report_id"] for x in records]
    if len(records) != 5000 or len(ids) != len(set(ids)):
        raise ValueError(f"Expected 5,000 unique rows, got {len(records)} rows and {len(set(ids))} IDs")
    records.sort(key=lambda x: int(x["report_id"]))
    selected = random.Random(seed).sample(records, size)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for order, item in enumerate(selected, 1):
        narrative_bytes = item["narrative"].encode("utf-8")
        manifest.append({"selection_order": order, "report_id": item["report_id"], "source_row_key": f"{source.name}:{item['source_line']}",
                         "narrative_sha256": sha(narrative_bytes), "narrative_characters": len(item["narrative"])})
    with (out / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
    metadata={"population_n":len(records),"unique_report_ids":len(set(ids)),"seed":seed,"sample_size":size,
              "method":"Python random.Random(seed).sample(sorted(records, key=numeric report_id), k)",
              "python_version":sys.version,"source_path":str(source.resolve()),"source_sha256":sha(raw),
              "selected_ids":[x["report_id"] for x in manifest],"manifest_sha256":sha((out/"manifest.csv").read_bytes()),
              "sampling_columns":["scam_id","narrative"],"outcome_or_tactic_labels_used":False}
    (out/"selection_metadata.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return metadata

if __name__ == "__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--source",type=Path,required=True);ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parent);ap.add_argument("--seed",type=int,default=2027)
    a=ap.parse_args();print(json.dumps(prepare(a.source,a.out,a.seed),indent=2))

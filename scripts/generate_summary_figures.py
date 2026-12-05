#!/usr/bin/env python3
"""Generate a publication-style SVG from the frozen process-aware summary CSV."""
from __future__ import annotations
import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/02_process_aware_extraction/results/STRUCTURAL_COMPARISON.csv"
OUTPUT = ROOT / "docs/figures/process_aware_structural_comparison.svg"


def main() -> None:
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = {}
    for arm in ("A", "B"):
        selected = [row for row in rows if row["configuration"] == arm]
        if not selected:
            raise SystemExit(f"missing_arm:{arm}")
        values[arm] = {
            "event_event_before": statistics.mean(float(x["event_to_event_before_assembly_mean"]) for x in selected),
            "event_event_after": statistics.mean(float(x["event_to_event_after_assembly_mean"]) for x in selected),
            "isolated_event_ratio": statistics.mean(float(x["isolated_event_ratio_mean"]) for x in selected),
            "largest_component_ratio": statistics.mean(float(x["largest_event_component_ratio_mean"]) for x in selected),
        }
    panels = [
        ("event_event_before", "Event-event relations before assembly", max(values["A"]["event_event_before"], values["B"]["event_event_before"])),
        ("event_event_after", "Event-event relations after assembly", max(values["A"]["event_event_after"], values["B"]["event_event_after"])),
        ("isolated_event_ratio", "Isolated-event ratio (mean)", 1.0),
        ("largest_component_ratio", "Largest event-component ratio (mean)", 1.0),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="560" viewBox="0 0 1100 560">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#1d2733}.title{font-size:23px;font-weight:700}.sub{font-size:14px;fill:#52616b}.label{font-size:15px}.val{font-size:13px}.axis{stroke:#bdc7cf;stroke-width:1}.a{fill:#436b8e}.b{fill:#d18748}</style>',
        '<text x="550" y="34" text-anchor="middle" class="title">Process-aware prompt: observed structural changes (10 reports)</text>',
        '<text x="550" y="58" text-anchor="middle" class="sub">A: existing GPT-6 Luna Joint • B: Process-Aware Joint • not a semantic quality evaluation</text>',
    ]
    for index, (key, label, maximum) in enumerate(panels):
        x0 = 70 + (index % 2) * 520
        y0 = 115 + (index // 2) * 215
        svg.extend((f'<text x="{x0}" y="{y0}" class="label">{label}</text>', f'<line x1="{x0}" y1="{y0+140}" x2="{x0+440}" y2="{y0+140}" class="axis"/>'))
        for column, arm in enumerate(("A", "B")):
            value = values[arm][key]
            height = 110 * value / maximum if maximum else 0
            x = x0 + 110 + column * 150
            y = y0 + 140 - height
            klass = "a" if arm == "A" else "b"
            svg.extend((f'<rect x="{x}" y="{y:.1f}" width="74" height="{height:.1f}" rx="3" class="{klass}"/>', f'<text x="{x+37}" y="{y-8:.1f}" text-anchor="middle" class="val">{value:.3f}</text>', f'<text x="{x+37}" y="{y0+162}" text-anchor="middle" class="val">{arm}</text>'))
    svg.extend(('<text x="550" y="535" text-anchor="middle" class="sub">More edges/connectivity can be supported or unsupported; narrative review is required.</text>', '</svg>'))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(svg) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()

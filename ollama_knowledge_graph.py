"""Build scam strategy graphs with a local Ollama model, without API keys."""

import json
from http.client import HTTPException
from urllib.error import URLError
from urllib.request import Request, urlopen
import math
import pandas as pd

from llm_knowledge_graph import CSV_PATH, PROJECT, PROMPT, RELATION_TYPES, StrategyGraph, build_graph, validate_graph


MODEL = "qwen2.5:3b"
OUTPUT = PROJECT / "outputs" / "sskg_ollama_3b_0.001_bounded"
SAMPLE = 0.001
RANDOM_SEED = 42
RUN_LOCAL = True
MAX_OUTPUT_TOKENS = 2048
REQUEST_TIMEOUT = 120

def load_sample():
    reports = pd.read_csv(
        CSV_PATH,
        usecols=["scam_id", "description"],
        dtype=str,
        keep_default_na=False,
    )

    # Exclude reports with empty descriptions.
    reports = reports[reports["description"].str.strip().ne("")]

    sample_size = math.ceil(len(reports) * SAMPLE)
    sample = reports.sample(n=sample_size, random_state=RANDOM_SEED)
    sample = sample.rename(columns={"scam_id": "source_row_id"})

    print(f"Selected {len(sample):,} of {len(reports):,} nonblank reports.")
    return sample.to_dict("records")

def correction_schema(data):
    schema = StrategyGraph.model_json_schema()
    choices = []
    for relation, (source_types, target_types) in RELATION_TYPES.items():
        sources = [node.id for node in data.nodes if node.type in source_types]
        targets = [node.id for node in data.nodes if node.type in target_types]
        if sources and targets:
            edge = json.loads(json.dumps(schema["$defs"]["Edge"]))
            edge["properties"]["source"]["enum"] = sources
            edge["properties"]["target"]["enum"] = targets
            edge["properties"]["relation"]["enum"] = [relation]
            choices.append(edge)
    if choices:
        schema["properties"]["edges"]["items"] = {"anyOf": choices}
    else:
        schema["properties"]["edges"]["maxItems"] = 0
    return schema


def extract_report(report, model):
    payload = {
        "model": model,
        "keep_alive": "30m",
        "messages": [
            {"role": "system", "content": PROMPT + "\nKeep labels concise. Use the shortest verbatim evidence quote that still supports the whole node or edge. Avoid repeating entire descriptions as evidence. Preserve all supported strategy components and relationships."},
            {"role": "user", "content": report["description"]},
        ],
        "format": StrategyGraph.model_json_schema(),
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": MAX_OUTPUT_TOKENS},
    }
    for attempt in range(2):
        request = Request(
            "http://localhost:11434/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            result = json.load(response)
        seconds = result.get("total_duration", 0) / 1e9
        generation_seconds = result.get("eval_duration", 0) / 1e9
        tokens = result.get("eval_count", 0)
        speed = tokens / generation_seconds if generation_seconds else 0
        print(f"Attempt {attempt + 1}: {seconds:.1f}s, {tokens} tokens, {speed:.1f} tokens/s")
        if result.get("done_reason") == "length":
            raise ValueError(f"Output reached MAX_OUTPUT_TOKENS={MAX_OUTPUT_TOKENS}; graph rejected as potentially incomplete.")
        data = StrategyGraph.model_validate_json(result["message"]["content"])
        errors = validate_graph(report, data)
        if not errors:
            return data
        if attempt == 0:
            print("Graph failed validation; asking Ollama to correct it once.")
            payload["format"] = correction_schema(data)
            payload["messages"].extend([
                {"role": "assistant", "content": data.model_dump_json()},
                {"role": "user", "content": "Correct these validation errors:\n" + "\n".join(errors)
                 + "\nReturn the full corrected graph. Use only supported relations; do not change node types just to pass validation."
                 + " promises_benefit requires an Actor or Claim source and a Claim target. A threat is not a promised benefit."
                 + " expresses_tactic points from a Claim, Event, or Action to a PsychologicalTactic, never the reverse."
                 + " Keep node IDs and types unchanged."
                 + " Correct unsupported evidence by copying exact text from the original report."
                 + " Do not paraphrase evidence or invent supporting text."
                 + " Review every edge against the report; do not omit supported relationships."},
            ])
    raise ValueError("Ollama graph is still invalid after one correction:\n" + "\n".join(errors))


def main():
    reports = load_sample()
    if not RUN_LOCAL:
        for report in reports:
            print(f"\n--- Report {report['source_row_id']} ---\n{report['description']}")
        print("Preview only. Set RUN_LOCAL = True to extract with local Ollama.")
        return

    OUTPUT.mkdir(parents=True, exist_ok=True)
    destinations = [OUTPUT / f"report_{number}.json" for number in range(1, len(reports) + 1)]
    for report, destination in zip(reports, destinations):
        if destination.exists():
            saved = json.loads(destination.read_text(encoding="utf-8"))
            if saved.get("report") != report or saved.get("model") != MODEL or saved.get("backend") != "ollama":
                raise ValueError(f"Saved report or model differs: {destination}. Choose a new OUTPUT folder.")
            print(f"Skipping saved graph: {destination.name}")
            continue
        print(f"Extracting report {report['source_row_id']} with {MODEL}...")
        try:
            data = extract_report(report, MODEL)
        except (ValueError, TimeoutError, URLError, ConnectionError, HTTPException) as error:
            failure = {"report": report, "error_type": type(error).__name__, "error": str(error)}
            with (OUTPUT / "failures.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(failure) + "\n")
            print(f"Extraction failed ({type(error).__name__}); recorded for review: {error}")
            continue
        saved = {"backend": "ollama", "model": MODEL, "report": report, "graph": data.model_dump()}
        with destination.open("x", encoding="utf-8") as output:
            json.dump(saved, output, indent=2)
        graph = build_graph(report, data)
        print(f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges; {destination}")
    print("Processing finished. Review failures.jsonl and manually check saved graphs.")


if __name__ == "__main__":
    main()
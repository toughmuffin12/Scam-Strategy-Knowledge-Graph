"""Learn one strategy vector per report: the R-GCN trained to predict tactics.

The R-GCN reads the outcome-masked graph and is trained on the nine
psychological tactics, never on money lost. Its mean-pooled hidden vector
(64 numbers) is the report's strategy vector. loss_by_cluster.py clusters these
vectors and train_gnn.py --strategy-vectors predicts loss from them, so the
vectors carry no information about the outcome they are tested on.

One model is trained on all reports (80% to fit, 20% to stop early), so every
vector lives in the same space and can be clustered together.
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from train_gnn import (
    MIN_CLASS_SUPPORT,
    SEED,
    SOURCE_PATH,
    STEP3_ROOT,
    TORCH_THREADS,
    fit_with_early_stopping,
    load_jsonl,
    predict,
)

DEFAULT_GRAPHS = STEP3_ROOT / "results" / "stage1_2238_graphs_outcome_masked.pt"
DEFAULT_OUTPUT = STEP3_ROOT / "results" / "strategy_vectors.pt"


def tactic_matrix(report_ids: list[str], tactics_by_report: dict[str, set[str]]) -> tuple[list[str], np.ndarray]:
    """Tactics with at least MIN_CLASS_SUPPORT positive and negative reports, and a 0/1 matrix of them."""
    counts = {
        tactic: sum(tactic in tactics_by_report[report_id] for report_id in report_ids)
        for tactic in sorted(set().union(*tactics_by_report.values()))
    }
    kept = [t for t, n in counts.items() if n >= MIN_CLASS_SUPPORT and len(report_ids) - n >= MIN_CLASS_SUPPORT]
    y = np.asarray([[int(t in tactics_by_report[r]) for t in kept] for r in report_ids], dtype=np.float32)
    return kept, y


def embed(model: torch.nn.Module, graphs: list[Data]) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model.strategy_vector(next(iter(DataLoader(graphs, batch_size=len(graphs))))).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the tactic R-GCN once and save one strategy vector per report.")
    parser.add_argument("--graphs", type=pathlib.Path, default=DEFAULT_GRAPHS)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(TORCH_THREADS)

    dataset = torch.load(args.graphs.resolve(), weights_only=True)
    report_ids = [row["report_id"] for row in dataset["graphs"]]
    source = {str(row["scam_id"]): row for row in load_jsonl(SOURCE_PATH)}
    tactics, y = tactic_matrix(report_ids, {r: set(source[r].get("psychological_tactics", [])) for r in report_ids})
    graphs = [
        Data(x=row["x"], edge_index=row["edge_index"], edge_type=row["edge_type"], y=torch.from_numpy(y[i : i + 1]))
        for i, row in enumerate(dataset["graphs"])
    ]

    model, validation, epoch = fit_with_early_stopping(
        graphs, np.arange(len(graphs)), dataset["num_relations"], SEED
    )
    validation_f1 = f1_score(y[validation], predict(model, graphs, validation) >= 0.5, average="macro", zero_division=0)
    vectors = embed(model, graphs)

    torch.save(
        {
            "report_ids": report_ids,
            "vectors": torch.from_numpy(vectors),
            "trained_on": tactics,
            "graphs": args.graphs.name,
            "kept_epoch": epoch,
            "validation_macro_f1": float(validation_f1),
        },
        args.output.resolve(),
    )
    print(f"{len(report_ids)} strategy vectors of size {vectors.shape[1]} from an R-GCN trained on {len(tactics)} tactics")
    print(f"Kept epoch {epoch}; tactic macro-F1 on the 20% validation reports: {validation_f1:.3f}")
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()

# Event-centric subgraph extraction

The frozen extraction produces event-centered 1-hop and 2-hop neighborhoods. Expansion traverses existing Event–Event edges to select members; original direction and predicates are never changed. Directly linked entities are retained as context. `results/03_subgraphs/subgraphs.jsonl` stores references by report, node indices, edge indices, and center event, avoiding duplicate embeddings.

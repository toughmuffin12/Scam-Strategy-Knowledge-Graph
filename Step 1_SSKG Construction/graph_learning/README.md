# Graph-learning interface

`src/pilot_b/learning.py` contains the relation-aware graph encoder and graph export helpers used for the Pilot B smoke test. `experiments/03_end_to_end_construction/results/graph_learning_smoke.json` records the test outcome. The smoke test exercises the software interface only: it does not train a model or establish a validated graph-level scam-strategy representation. Outcome prediction requires a separately defined observation cutoff and leakage-controlled split.

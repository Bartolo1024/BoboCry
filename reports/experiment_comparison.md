# Experiment comparison

Smoke results are technical checks, not research estimates. Compare only compatible tasks and label spaces.

| Run | Model | Mode | Split | Train / val / test | Macro F1 | Balanced accuracy | Seconds | Trainable parameters | Leakage assessment |
|---|---|---|---|---|---|---|---|---|---|
| ast_local_smoke | ast | frozen_backbone | random_stratified | 20 / 10 / 10 | 0.15714285714285714 | 0.2 | 47.9 | 5381 | Unknown/shared infant identities can inflate random-split results.; Bounded technical smoke test; scores are not research performance estimates. |
| mfcc_baseline_smoke | mfcc_mlp | frozen_backbone | random_stratified | 20 / 10 / 10 | 0.1 | 0.1 | 5.8 | 3557 | Unknown/shared infant identities can inflate random-split results.; Bounded technical smoke test; scores are not research performance estimates. |

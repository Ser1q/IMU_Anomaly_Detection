# RandomForest: Federated vs Centralized — IMU Fall Detection

**Dataset:** 10 subjects · 63 IMU sensor channels · 128-row sliding windows (32-row stride)  
**Held-out subject:** sub9 (leave-one-subject-out, never participates in training)  
**Model params:** `n_estimators=100`, `max_depth=10`, `class_weight="balanced"`  
**Date run:** 2026-04-29

---

## Results at a Glance

| Metric | Centralized RF | Federated RF (FedForest) | Delta |
|---|---|---|---|
| **Held-out Accuracy** | **0.8956** | 0.8031 | −0.0925 |
| **Held-out AUC** | **0.9516** | 0.8710 | −0.0806 |
| Held-out Log-loss | **0.3068** | 0.5131 | +0.2063 |
| Local / train Accuracy | 0.9818 | 0.8344 | — |
| Local / train AUC | 0.9983 | 0.9617 | — |
| Total trees in global model | 100 | 900 (9 × 100) | — |
| Wall-clock time | ~16 s | ~586 s (20 rounds) | ~37× slower |
| Raw data leaves device | Yes | **No** | — |

---

## Per-Round Federated Metrics

All rounds stabilize after round 1 — this is expected behavior for tree pooling (see [Why Results Are Flat](#why-federated-results-are-flat)).

| Round | Local Acc | Local AUC | Held-out Acc | Held-out AUC |
|---|---|---|---|---|
| 0 (init) | — | — | 0.7208 | 0.7874 |
| 1 | 0.8344 | 0.9617 | 0.8031 | 0.8710 |
| 2–20 | 0.8344 | 0.9617 | 0.8031 | 0.8710 |

---

## Setup Differences

|  | Centralized RF | Federated RF (FedForest) |
|---|---|---|
| Training data | All 9 subjects pooled, one fit | Per-subject local training, tree pooling at server |
| Scaler | One global scaler on all training windows | Each client fits its own local scaler |
| Trees in final model | 100 | 900 per round (9 clients × 100 trees each) |
| Aggregation | — | FedForest: `estimators_` lists merged on server |
| Framework | sklearn only | Flower (flwr) + Ray simulation |
| Data privacy | Raw data centralized | Raw data stays on each client |

---

## Key Findings

### 1. Centralized wins on generalization to unseen subjects

The centralized model achieves **89.56% accuracy and 95.16% AUC** on sub9, versus **80.31% accuracy and 87.10% AUC** for FedForest. The gap (~9 pp accuracy, ~8 pp AUC) is the direct cost of data isolation. The centralized model trains on all 33,443 windows at once, letting the RF learn decision boundaries that span the full inter-subject variation. Each federated client only sees ~3,700 windows from a single subject (~11× less training data per client before pooling).

### 2. Tree pooling does not close the centralized–federated gap

FedForest assembles 900 trees (9 × 100) versus the centralized model's 100 trees. Despite having 9× more trees, the federated model underperforms. Quantity of trees does not compensate for the limited diversity in each client's training distribution — each tree was grown from one subject's biometric profile.

### 3. Why federated results are flat after round 1 {#why-federated-results-are-flat}

RandomForest is a non-parametric, non-iterative learner. Unlike neural networks, re-training on the same fixed data with the same random seed produces identical trees every round. Because no client changes its data between rounds and there is no global parameter fed back into local training (FedForest clients train from scratch each round), every round produces an identical pool of trees. This is not a bug — it reflects that RF has no gradient-based update rule to improve from communication.

**Implication for research:** If iterative improvement is needed, consider:
- Growing more trees per round and sub-sampling differently each round (vary `random_state` per round)
- Switching to gradient-boosted trees with a federated boosting protocol (e.g., FedXGBoost)
- Keeping the federated architecture but switching to a neural model (CNN, MLP) that genuinely benefits from round-to-round weight refinement

### 4. Large gap between local and held-out metrics

| Split | Federated | Centralized |
|---|---|---|
| Local / train | acc=0.8344 · AUC=0.9617 | acc=0.9818 · AUC=0.9983 |
| Held-out (sub9) | acc=0.8031 · AUC=0.8710 | acc=0.8956 · AUC=0.9516 |

Both models degrade on the unseen subject, confirming that fall detection is highly subject-dependent. The centralized model is better at bridging this gap because it sees the full inter-subject variance during training.

### 5. Privacy vs. performance trade-off

FedForest achieves ~80% accuracy without any raw data leaving the client devices. Depending on the use case (clinical wearables, regulated health data), this trade-off may be acceptable or even required. The ~9 pp accuracy cost is the concrete privacy premium in this dataset.

---

## Recommendations

1. **Use centralized RF as the upper-bound baseline** when data sharing is permitted and performance is the priority.
2. **Use FedForest when data privacy is non-negotiable** — 80% accuracy / 87% AUC on an unseen subject is still a useful detector.
3. **Do not run FedForest for more than 1–2 rounds** with a fixed random seed — additional rounds add computation with zero improvement.
4. **To improve federated performance**, vary `random_state` each round or increase `N_ESTIMATORS` per client to introduce diversity across rounds.
5. **Consider a federated CNN/MLP** (prior v4 of this codebase) if iterative inter-round improvement is required — neural models genuinely benefit from weight averaging across rounds.

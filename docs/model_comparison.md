<!-- generated:start -->
# Model Comparison — Session 5

All 4 models were trained on a **chronological** train/val/test split
(70/15/15 by timestamp span, not row count) of the synthetic transaction
dataset (see `docs/dataset.md`) -- no future transactions leak into
training. The classification threshold for each model was selected on the
**validation** set to hit the target false-positive rate from
PROJECT.md #6 (recall >= 90% at FPR <= 2%), then applied unchanged to the
held-out **test** set to produce the precision/recall/F1 numbers below.
AUC-PR is threshold-independent and computed directly on test. Plain
accuracy is not reported anywhere, deliberately -- at a ~0.2% fraud rate
it would be >99% for a model that never flags anything.

Class imbalance is handled via **class weighting**, not SMOTE, for every
model -- see the "Imbalance strategy" column below and the training
scripts (`training/train_*.py`) for the per-model mechanism and rationale.

## Results

| Model | AUC-PR | Precision | Recall | F1 | Recall @ FPR<=2% (val) | Threshold | Train time (s) | Imbalance strategy |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.3120 | 0.0790 | 0.7858 | 0.1435 | 0.7911 | 0.8168 | 6.8 | class_weight=balanced |
| Random Forest | 0.6554 | 0.0924 | 0.8628 | 0.1669 | 0.8802 | 0.3728 | 614.6 | class_weight=balanced_subsample |
| Isolation Forest | 0.0497 | 0.0434 | 0.5197 | 0.0801 | 0.5128 | -0.0621 | 27.5 | unsupervised, contamination set from train fraud rate |
| LSTM | 0.6752 | 0.0907 | 0.8602 | 0.1641 | 0.8644 | 0.8239 | 207.2 | pos_weight=505.2 in BCEWithLogitsLoss |

*(Numbers above are pulled live from MLflow by `training/compare_models.py`
-- rerun it after retraining to refresh this table.)*

![Model comparison](eda/model_comparison.png)

## Recommendation

**LSTM** is the recommended production candidate: it has
the highest AUC-PR (0.6752) of the 4 models, which
matters more than any single-threshold metric here since AUC-PR summarizes
ranking quality across the full precision/recall tradeoff -- the threshold
actually deployed can still be tuned independently at serving time (and
will be, formally, in Session 7's staged rollout).

Random Forest achieves the highest recall at the FPR<=2% operating
point (0.8628), which is the more relevant number if
the deployment goal is "catch as much fraud as possible within a fixed
false-positive budget" rather than overall ranking quality -- worth
revisiting once real (non-synthetic) traffic and a real cost-of-a-false-
positive number are available.

Isolation Forest's numbers reflect that it never sees `is_fraud` during
training (contamination is set from the training split's fraud rate, not
learned) -- it's included as the unsupervised anomaly-detection baseline
PROJECT.md calls for, not because it's expected to beat the 3 supervised
models on this labeled dataset.

<!-- generated:end -->

## Why recall stops near 86-88% (error analysis, 2026-12-25)

`training/error_analysis_by_pattern.py` scores the test split with the local
Random Forest (reproduces the logged recall exactly, 86.28%, 1,545 test
fraud rows) and labels each fraud row by the generator pattern that made it:

| Pattern (from `inject_fraud`) | Test fraud rows | Recall at the FPR<=2% threshold |
|---|---|---|
| C: new device + high amount | 485 | 98.6% |
| A: velocity burst (8 txns in 10 min) | 632 | 87.7% (txns 2-8 of a burst: ~99%; **txn 1: 3.8%**, 79 rows) |
| B: geo-impossible, far city | 407 | 73.7% |
| B: "far" city equals home city | 21 | 4.8% |

What limits it, with the evidence:
- **First transaction of a burst (79 rows, 5.1% of fraud):** nothing in its
  own history marks it as fraud; only later transactions reveal the burst.
  No model that scores each transaction on past data can catch it.
- **Geo fraud looks exactly like legitimate travel by construction:** the
  generator makes 3% of ALL legit transactions "travel" (random city, same
  category/amount/device distribution, independent per transaction), and
  geo fraud is built the same way. 2.88% of legit test rows are away from home.
  Missed geo fraud is not closer to home (median 2,314km vs 1,752km for caught
  rows), so a distance feature cannot separate them. Catching them all would
  cost ~2.9% FPR, which is above the 2% budget.
- **Consequence (measured on test scores):** Random Forest reaches 87.8%
  recall at exactly 2% FPR, **90% at 2.33% FPR**, 94% at 2.94%, ~96% at 4%.
  The ~96% ceiling matches the undetectable share (burst-first + same-city,
  ~6.5% of fraud).

So the 90% @ FPR<=2% target from PROJECT.md is, on this synthetic dataset,
at or beyond what any per-transaction model can do; modelling changes (LSTM
tuning, boosting, blending) can move recall by about a point, not four. The
honest options are to report the target as unmet with this analysis, or to
restate it as 90% at FPR<=2.5% (which RF meets). Caveat: this is one
Random Forest on one split; the LSTM was not analysed the same way.

## LightGBM (added 2026-12-21)
Hypothesis: gradient boosting often beats Random Forest on tabular data, so it
might lift recall. Result on the same chronological split (run
`training/train_lightgbm.py`): **AUC-PR 0.6125, recall 82.4% at FPR<=2%,
precision 9.0%**, 56s, early-stopped at tree 64. That is below Random Forest
(0.655 / 86.3%) and the full-scale LSTM (0.675 / 86.0%), so the hypothesis was
not supported with default-ish settings and it was not promoted.
One thing learned on the way: with the same "balanced" weight the other
models use (`scale_pos_weight` ~505), boosting is unstable (train AUC-PR
collapsed to 0.07; validation AUC-PR peaked at tree 3 of 300). Unweighted
boosting reached ~0.61. Not done: hyperparameter search for LightGBM; one
tree already reaches validation AUC-PR ~0.60, which hints the ceiling may be
the features/synthetic fraud patterns, not the model family (unverified).
LightGBM is not in `compare_models.py`'s table; numbers are from its MLflow run.

## Running training scripts

Everything between the `generated` markers above is rewritten by
`training/compare_models.py`; text outside them (this section, the
"What I'd try" list and its status notes) is preserved on regeneration.

`mlflow==2.12.2` needs `protobuf<5` (`requirements.txt` pins
`protobuf>=4.25,<5`). In a fresh venv, `pip install -r requirements.txt` is
enough. If you run against a global Python that already has protobuf 6.x
(import fails with `cannot import name 'service' from 'google.protobuf'`),
without touching that environment:

```bash
pip install --target .protobuf4 protobuf==4.25.5
PYTHONPATH=.protobuf4 python training/train_lstm.py
PYTHONPATH=.protobuf4 python training/compare_models.py   # needs MLflow up
```

## What I'd try with more time

- Hyperparameter search (currently single fixed configs per model) --
  particularly Random Forest depth/leaf-size and the LSTM's hidden size /
  sequence length, both chosen as reasonable defaults rather than tuned.
- Train the LSTM on the full 5M-row dataset rather than the 10,000-account
  (~1M row) subsample used here (a deliberate local-GPU scale tradeoff,
  documented in `training/train_lstm.py`) -- likely via SageMaker in
  Session 6, which is exactly the kind of workload a managed training job
  is for. **Status (2026-12-21): done locally, not on SageMaker.** Retrained
  on all 50,000 accounts (5.01M rows) on the local GTX 1650 Ti: 3 epochs,
  207s, AUC-PR 0.6752 (vs 0.6413 at 10k accounts), recall 86.0% at FPR<=2%
  (vs 88.1% at 10k). More data raised ranking quality but lowered recall at
  the chosen threshold, so the LSTM now leads on AUC-PR and Random Forest
  (86.3%) edges it on recall. The registry's production model is still
  Random Forest: the LSTM has not been through the shadow/canary gates.
- An explicit padding mask for the LSTM's left-padded short sequences,
  instead of relying on the network to learn to ignore normalized-zero
  padding steps.

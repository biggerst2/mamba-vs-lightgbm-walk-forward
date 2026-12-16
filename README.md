# Mamba-1 vs GRU vs LightGBM: walk-forward comparison on NQ futures

## What it is

A single experiment from February 2026: does a sequence model beat a gradient-boosted tree at predicting the 5-minute forward return of NQ (E-mini Nasdaq-100) futures from order-book features? The repository has a Mamba-1 selective state-space model implemented in plain PyTorch (with a parallel associative scan instead of the CUDA kernel), a GRU of the same width, and a LightGBM baseline. All three are evaluated on the same 21 walk-forward folds.

LightGBM won.

## Architecture

From `scripts/step3_mamba_vs_lgbm.py`:

- **Inputs**: 70 features per bar (15 level-1 order-book features, 8 MBO features, 47 derived features from `src/features/derived_features.py`). Sequence models see 300 bars of 1 s (5 minutes); a new sample every 10 s.
- **Target**: forward return in ticks over 5 minutes (regression for the sequence models, MSE loss). LightGBM is trained as a binary classifier on the 5-minute direction label (200 rounds, depth 6, 31 leaves) and its score is ranked against the forward return.
- **Mamba-1 model**: `Linear(70 -> 64)`, 2 residual blocks (pre-LayerNorm, selective SSM with d_state 16, depthwise causal conv of width 4, input-dependent B, C and step size, SiLU gate, dropout 0.3), LayerNorm on the last time step, `Linear(64 -> 1)`. The scan is a Hillis-Steele parallel prefix scan in float32 (9 parallel steps for 300 time steps). About 36.6K parameters by my count from the layer definitions.
- **GRU model**: `Linear(70 -> 64)`, 2-layer GRU with hidden size 64, LayerNorm, `Linear(64 -> 1)`. About 54.7K parameters by my count.
- **Training**: AdamW, learning rate 1e-3, cosine schedule, batch 1024, up to 30 epochs, early stopping on validation IC (patience 5), mixed precision.
- **Walk-forward**: 16 training days, 4 validation days, 5 test days; the window slides by 5 days. 21 folds, test periods from 2025-09-29 to 2026-02-24. Each model is retrained in every fold.
- **Metric**: Spearman rank correlation (IC) between prediction and realised 5-minute forward return, pooled over the 5 test days of a fold.

## What I ran and what happened

Numbers computed from `results/step3_results.json` (21 folds):

| Model | Mean fold IC | Median | Std across folds | Folds with IC > 0 | t-stat of mean |
|---|---|---|---|---|---|
| LightGBM | **0.032** | 0.031 | 0.033 | 18 / 21 | 4.4 |
| GRU | 0.022 | 0.028 | 0.037 | 17 / 21 | 2.8 |
| Mamba-1 | 0.012 | 0.022 | 0.032 | 14 / 21 | 1.7 |

Fold by fold, LightGBM beat Mamba in 16 of 21 folds (mean difference 0.020, paired t 3.4) and beat the GRU in 11 of 21 (mean difference 0.010, paired t 1.2, not significant). LightGBM or GRU had the best IC in 10 folds each; Mamba in one.

![Per-fold test IC](results/fold_ic.png)

So on this data and at this size, the plain-PyTorch Mamba did not add anything over a GRU, and neither sequence model beat the tree. An IC of 0.03 on a 5-minute horizon is small: in the later steps of this project (exit timing and distillation, separate repositories) strategies built on this LightGBM score did not survive cost and threshold robustness tests. This comparison measures ranking skill only, not tradability.

## Repository layout

```
scripts/step3_mamba_vs_lgbm.py   models, parallel scan, data loading, walk-forward loop, summary
src/features/derived_features.py the 47 derived features computed from the base features
src/features/advanced_ofi.py     order-flow-imbalance features (imported by the derived features)
src/features/mbo_parser.py       MBO event parsing helpers
results/step3_results.json       per-fold IC for the three models
results/fold_ic.png              chart of the per-fold IC, drawn from the JSON
```

## How to run

Python 3.11, `pip install -r requirements.txt`, a CUDA GPU for reasonable speed.

The script imports the features as the package `nq_ts_rl_work`. Clone this repository into a folder named `nq_ts_rl_work` and run `python nq_ts_rl_work/scripts/step3_mamba_vs_lgbm.py` from the parent folder. It expects one processed `.npz` file per trading day under `nq_ts_rl_work/data/processed/`, containing the 23 base features at 100 ms and the label arrays (`direction_5min`, `fwd_ret_ticks_5min`).

Data is **not included**. The project used CME Globex NQ MBO data from Databento, which is licensed and must be obtained from the vendor; the processing pipeline that turns MBO into the per-day files is in the `mamba2-deeplob-teacher-student` repository.

## Limitations

- One instrument, about five months of test periods, one run per fold (no seeds averaged).
- The sequence models and LightGBM do not see identical sample sets: LightGBM trains on one row every 10 s across all 20 training-plus-validation days (no early stopping) and is scored on one row every 10 s of the test days, while the sequence models train on 16 days, early-stop on 4, and need 5 minutes of history before their first sample each day. The comparison is fair in data period, not in exact sample set.
- IC is pooled over the 5 days of each fold, not averaged per day.
- The Mamba implementation is my own simplified Mamba-1 (single step-size channel, no hardware-aware kernel); a full Mamba with more capacity might behave differently. Model size was kept small on purpose because training data is small.
- The parameter counts are my arithmetic from the code, not printed by the run.

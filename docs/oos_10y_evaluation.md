# 10-Year Out-of-Sample Evaluation & Ablation Study (2016–2026)

This document summarizes our strictly causal 10-year out-of-sample (OOS) evaluation of **RegimeMesh Option C** (`Wasserstein HMM` × `Robust Fuzzy Jump Ensemble`) on Japanese equity and global macro indicators, including both the main `K=3 + Sequential PCA` study and the `K=2` PCA ablation and disagreement diagnosis.

---

## 1. Evaluation Protocol

- **OOS Evaluation Window**: `2016-01-04` to `2026-12-24` (**2,682 trading days / 10.64 years**)
- **Features (12D)**: 6 domestic equity features (same-day close) + 6 overseas/FX/yield features (strictly previous business day confirmed values, `allow_exact_matches=False`)
- **Rolling Window**: `window_size = 500` trading days, `refit_step = 20` trading days, `jump_penalty = 2.0`, `seed = 42`
- **Execution & Cost**: Close-confirmed signal at day `t` applied to day `t+1` return; **10.0 bps** one-way transaction cost
- **Zero-Lookahead Verification**: Future-mutation invariance test **PASSED** (PCA coordinates, HMM filtered probabilities, Fuzzy Jump probabilities, ensemble probabilities, agreement flags, and TV confidence are bit-for-bit identical before the cut date)

---

## 2. Main Study: `K=3` with Rolling Sequential PCA (4 PCs)

Sequential PCA (`examples/causal_pca.py`) fits `CausalRobustScaler` + 4-component PCA strictly inside each 500-day rolling window (mean cumulative explained variance **83.9%**, range 78.3%–88.6%), aligning eigenvector signs via dot product against the previous refit. Exposure bounds: `[0.2, 1.0]`.

### Full-Period Performance (2016–2026)

| Strategy | CAGR (%) | AnnVol (%) | Sharpe | Sortino | MaxDD (%) | Calmar | AvgExp (%) | Turn/yr | Switch/yr | Agree (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Benchmark (Buy & Hold) | 11.76 | 22.00 | 0.62 | 0.60 | -31.80 | 0.37 | 100.0 | 0.00 | - | - |
| Baseline (SMA200) | 5.81 | 15.84 | 0.44 | 0.43 | -29.87 | 0.19 | 75.0 | 8.12 | 10.1 | - |
| Ablation A (PCA + HMM) | 5.98 | 14.82 | 0.47 | 0.46 | -24.45 | 0.24 | 74.0 | 8.36 | 19.0 | - |
| Ablation B (PCA + FuzzyJump) | 8.36 | 18.53 | 0.53 | 0.52 | -33.25 | 0.25 | 79.8 | 6.21 | 14.6 | - |
| **Proposed (RegimeMesh Gate)** | **6.15** | **12.43** | **0.54** | **0.55** | **-20.91** | **0.29** | **57.2** | **12.72** | **20.6** | **60.0** |
| **Proposed (RegimeMesh Cont.)** | **6.00** | **12.34** | **0.53** | **0.54** | **-18.26** | **0.33** | **57.8** | **12.07** | **20.6** | **60.0** |

### Subperiod Breakdown (Sharpe / MaxDD)

| Subperiod | B&H Sharpe (MaxDD) | SMA200 Sharpe (MaxDD) | Proposed Gate Sharpe (MaxDD) | Proposed Cont. Sharpe (MaxDD) |
| :--- | ---: | ---: | ---: | ---: |
| **2016–2019 (Low-Vol / Bull)** | 0.41 (-21.07%) | 0.14 (-28.62%) | **0.70 (-13.80%)** | **0.68 (-12.37%)** |
| **2020 (COVID Tail Event)** | 0.78 (-31.27%) | 0.80 (-13.85%) | 0.12 (-16.77%) | 0.18 (-16.11%) |
| **2022–2024 (Inflation / Rate Hike)** | 0.58 (-25.50%) | 0.37 (-18.34%) | 0.39 (-11.66%) | 0.37 (-10.70%) |
| **2025–2026 (Recent Regime)** | 0.95 (-22.32%) | 0.98 (-16.93%) | 0.96 (-15.72%) | 0.89 (-16.39%) |

### Model Agreement Separation (`K=3 + Sequential PCA`)
- **Agreement days (`60.0%`, 1,610 days)**: Next-day annualized return **`+18.73%`** (Sharpe **`+0.94`**)
- **Disagreement days (`40.0%`, 1,072 days)**: Next-day annualized return **`+5.76%`** (Sharpe **`+0.23`**)

![Equity and Drawdown](assets/01_equity_and_drawdown.png)
![Regimes and Confidence](assets/02_regimes_and_confidence.png)
![Sequential PCA Stability](assets/03_pca_stability.png)

### Critical Review (`K=3`)
- **Strengths**: Cuts MaxDD by ~11–13.5 percentage points vs Buy & Hold (`-20.91%` / `-18.26%` vs `-31.80%`) and outperforms SMA200, HMM-only, and FuzzyJump-only in full-period Sharpe and Calmar.
- **Limitations**:
  - **Cash Drag**: Lower average exposure (`57.2%`) sacrifices CAGR in strong bull markets (`6.15%` vs `11.76%`).
  - **Long-Horizon PCA Axis Drift**: While adjacent-window cosine similarity stays high (`[0.995, 0.949, 0.912, 0.937]`), similarity against the initial 2013–2015 basis rotates over a decade as macro correlations evolve.
  - **1-Day Execution Lag**: Sudden crash onsets (e.g., March 2020) still incur initial-day impact under strictly causal `t → t+1` execution.

---

## 3. `K=2` PCA Ablation & Disagreement Diagnosis

To test whether dimensionality reduction helps or hurts in binary (`K=2`) regime detection, we ran a 1-to-1 ablation over the exact same 2,682-day OOS window with exposure `[1.0 .. 0.5]`.

### `No-PCA (12D raw)` vs `Sequential PCA (4 PCs)` (`K=2`)

| Setting | Strategy | CAGR (%) | AnnVol (%) | Sharpe | MaxDD (%) | Agree (%) | Agreement Next-Day Sharpe | Disagreement Next-Day Sharpe |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **No-PCA (12D raw)** | FuzzyJump only | 8.49 | 16.36 | 0.58 | -23.56 | - | - | - |
| **No-PCA (12D raw)** | RegimeMesh Gate | 7.72 | 15.43 | 0.56 | -25.43 | **82.4** | **+0.67** (+15.02% ann.) | **+0.32** (+6.62% ann.) |
| **Sequential PCA (4 PCs)** | FuzzyJump only | 9.47 | 17.38 | 0.61 | -24.94 | - | - | - |
| **Sequential PCA (4 PCs)** | RegimeMesh Gate | 6.47 | 13.61 | 0.53 | -22.42 | **64.7** | **+0.32** (+6.49% ann.) | **+1.05** (+26.48% ann.) |

### Why Did `K=2 + Sequential PCA` Invert Disagreement Returns?

A 2×2 state cross-tabulation (`HMM` × `FuzzyJump`) revealed that adding rolling PCA to `K=2` shifted **-21.8%pt** of `(Calm, Calm)` agreement days into the two disagreement cells (`+11.9%pt` into `(HMM=Calm, FJ=Stress)` and `+10.9%pt` into `(HMM=Stress, FJ=Calm)`):

| 2×2 Cell (`K=2 + Sequential PCA`) | Days | Share (%) | Next-Day Ann. Ret (%) | Next-Day Sharpe | Avg VIX | Avg 60dDD (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `(HMM=Calm, FJ=Calm)` | 815 | 30.4 | +5.58 | +0.35 | 15.90 | -1.95 |
| `(HMM=Stress, FJ=Stress)` | 765 | 28.5 | +5.01 | +0.20 | 20.73 | -6.83 |
| **A: `(HMM=Calm, FJ=Stress)`** | 557 | 20.8 | **+17.98** | **+1.06** | 16.07 | -2.75 |
| **B: `(HMM=Stress, FJ=Calm)`** | 545 | 20.3 | **+32.89** | **+1.12** | 21.65 | -7.39 |

- **Practical Takeaway**: For `K=2`, compressing 12 features into 4 rotating PCs causes the two paradigms to diverge during calm-trend continuations (Cell A) and post-crash V-shaped rebounds such as April–May 2020 (Cell B). If you use a binary (`K=2`) confidence gate, **prefer raw features (`No-PCA`)** where agreement/disagreement separation remains monotonic (`+0.67` vs `+0.32`), or use `K=3` so transitional states have a dedicated `Neutral / Range` cluster.

![K=2 4-Cell Disagreement Full Period](assets/04_disagreement_4cell_full.png)
![K=2 4-Cell Disagreement 2020 COVID Zoom](assets/05_disagreement_4cell_2020_zoom.png)

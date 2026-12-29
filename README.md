# RegimeMesh

[![CI](https://github.com/kias7410/regimemesh/actions/workflows/ci.yml/badge.svg)](https://github.com/kias7410/regimemesh/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**[日本語版 README はこちら (Japanese)](README.ja.md)**

**RegimeMesh** is a lightweight, pluggable, strictly causal hybrid clustering framework for multidimensional financial market regime identification.

- **Pure NumPy + SciPy core**: Zero heavy ML framework dependencies (`numpy>=1.24`, `scipy>=1.10` only — including pure-NumPy `CausalPCA`).
- **Verified Zero-Lookahead Causality**: Every rolling walk-forward estimator and Layer 6 overlay is tested with future-mutation invariance tests (`X[t_cut:]` perturbations cannot alter outputs for `t < t_cut`).
- **6-Layer Pluggable Architecture (4-Layer Core + 2 Optional Layers)**:
  - **Core Layers (1–4)**: Preprocessing (`CausalRobustScaler`, `CausalPCA`) → Robust Loss & Feature Weighting (`l2`/`huber`/`tukey`) → Temporal DP & Hungarian Identity Tracking → Single-Paradigm Engines (**Core** `RegimeMeshModel`, `WassersteinHMM`, `SlicedWassersteinJumpModel`).
  - **Optional Layer 5 (`regimemesh.meta`)**: Unified `RegimeSignal` contract, fusion engines (**Tail** `MultiViewRegimeModel`, **Gate** `HeterogeneousRegimeEnsemble`), causal economic ordering (`causal_stress_order`), and uncertainty/validity metrics (`compute_tv_confidence`, `compute_normalized_entropy`, `check_signal_validity`).
  - **Optional Layer 6 (`regimemesh.control`)**: Decision gating & risk overlays (`apply_confidence_gate`, `apply_continuous_confidence_gate`, `probs_to_exposure`, `apply_asymmetric_hysteresis`, `apply_safe_fallback`, `apply_vol_target_overlay`).

---

## Installation

```bash
# Core library (NumPy + SciPy only)
pip install git+https://github.com/kias7410/regimemesh.git

# Local development & tests
git clone https://github.com/kias7410/regimemesh.git
cd regimemesh
pip install -e ".[dev]"

# Optional dependencies for public market examples (pandas, matplotlib, yfinance, scikit-learn)
pip install -e ".[examples]"
```

---

## Quickstart

```python
import numpy as np
from regimemesh import (
    EnsembleConfig,
    HeterogeneousRegimeEnsemble,
    RegimeMeshConfig,
    WassersteinHMMConfig,
    apply_confidence_gate,
)
from regimemesh.evaluation import generate_synthetic_regime_series

# Synthetic 10D market features (6 informative + 4 noise + 4% fat-tail outliers)
X, _ = generate_synthetic_regime_series(n_steps=500, n_noise_features=4, outlier_rate=0.04, seed=42)

cfg = EnsembleConfig(
    n_regimes=3,
    alpha=0.5,
    jm=RegimeMeshConfig(n_regimes=3, jump_penalty=2.0, fuzziness=1.5, loss_name="tukey", seed=42),
    hmm=WassersteinHMMConfig(n_regimes=3, covariance_type="diag", cov_reg=0.05, seed=42),
    seed=42,
)

# Strictly causal rolling walk-forward inference (zero lookahead)
res = HeterogeneousRegimeEnsemble(cfg).fit_rolling_causal(X, window_size=200, refit_step=25)
gate_scales = apply_confidence_gate(res.confidence[200:], high_thresh=0.7, low_thresh=0.4)
print("OOS mean confidence:", round(float(np.mean(res.confidence[200:])), 3))
```

Run the included demos and test suite:

```bash
pytest -v                               # 15 unit + future-mutation invariance tests
python examples/quickstart_synthetic.py # Zero-external-data synthetic quickstart
python examples/quickstart_yfinance.py  # Public market quickstart (requires .[examples])
python examples/benchmark_synthetic.py  # Core vs KMeans / HardJump benchmark
```

---

## 10-Year Out-of-Sample Validation Highlights (2016–2026)

We evaluated **Gate** (`HeterogeneousRegimeEnsemble`, `K=3` with rolling 500-day Causal Sequential PCA, 4 PCs) on 10.64 years (**2,682 trading days**, `2016-01-04` to `2026-12-24`) of Nikkei 225 + macro/overseas indicators under strictly causal alignment (`t` close signal → `t+1` return, 10 bps one-way cost, exposure floor `0.2`).

| Strategy | CAGR (%) | AnnVol (%) | Sharpe | MaxDD (%) | Calmar | AvgExp (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Benchmark (Buy & Hold) | 11.76 | 22.00 | 0.62 | -31.80 | 0.37 | 100.0 |
| Baseline (SMA200) | 5.81 | 15.84 | 0.44 | -29.87 | 0.19 | 75.0 |
| Ablation A (PCA + Wasserstein HMM) | 5.98 | 14.82 | 0.47 | -24.45 | 0.24 | 74.0 |
| Ablation B (PCA + Robust Fuzzy Jump) | 8.36 | 18.53 | 0.53 | -33.25 | 0.25 | 79.8 |
| **Proposed (RegimeMesh Gate)** | **6.15** | **12.43** | **0.54** | **-20.91** | **0.29** | **57.2** |
| **Proposed (RegimeMesh Cont.)** | **6.00** | **12.34** | **0.53** | **-18.26** | **0.33** | **57.8** |

![10-Year OOS Equity and Drawdown](docs/assets/01_equity_and_drawdown.png)

### Key Empirical Findings (Strengths & Honest Limitations)
- **Drawdown Control & Agreement Separation (`K=3 + Sequential PCA`)**: MaxDD dropped from `-31.80%` (B&H) / `-29.87%` (SMA200) to `-20.91%` (Gate) and `-18.26%` (Continuous). Next-day annualized returns cleanly separated between **model agreement** (`60.0%` of days: `+18.73%`, Sharpe `+0.94`) and **disagreement** (`40.0%`: `+5.76%`, Sharpe `+0.23`).
- **Cash Drag**: Defensive exposure (`57.2%` average) significantly reduced volatility and drawdown, but trailed Buy & Hold CAGR in strong bull markets (`6.15%` vs `11.76%`).
- **Critical `K=2` Ablation Finding**: Combining `K=2` with rolling Sequential PCA doubled model disagreement (`17.6%` → `35.3%`) and *inverted* the disagreement return profile (Sharpe `+1.05` in disagreement cells, driven by post-crash rebounds), whereas `K=2` **without PCA (12D raw)** preserved clean separation (`82.4%` agreement Sharpe `+0.67` vs disagreement `+0.32`).

See the full analysis and all 5 diagnostic charts in [docs/oos_10y_evaluation.md](docs/oos_10y_evaluation.md) and the theoretical design & 9-paper bibliography in [docs/architecture.md](docs/architecture.md).

---

## Disclaimer

This software is provided for **research and educational purposes only** and does not constitute financial, investment, or trading advice. Past out-of-sample backtest results do not guarantee future performance.

## License

MIT License — see [LICENSE](LICENSE).

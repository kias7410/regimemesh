"""Minimal zero-external-data quickstart for RegimeMesh (Option A & Option C).

Runs strictly causal walk-forward regime detection on synthetic multidimensional
financial regimes with noise dimensions and fat-tail outliers.

Usage:
    python examples/quickstart_synthetic.py
"""

from __future__ import annotations

import numpy as np

from regimemesh import (
    EnsembleConfig,
    HeterogeneousRegimeEnsemble,
    LSHADEConfig,
    RegimeMeshConfig,
    RegimeMeshModel,
    WassersteinHMMConfig,
    apply_confidence_gate,
)
from regimemesh.evaluation import evaluate_regime_predictions, generate_synthetic_regime_series


def main() -> None:
    x, y_true = generate_synthetic_regime_series(
        n_steps=500,
        n_noise_features=4,
        outlier_rate=0.04,
        seed=42,
    )
    window_size = 200
    refit_step = 25

    print("=== 1. Option A: L-SHADE x Robust Fuzzy Jump (Strictly Causal Walk-Forward) ===")
    cfg_a = RegimeMeshConfig(
        n_regimes=3,
        jump_penalty=2.0,
        fuzziness=1.5,
        loss_name="tukey",
        use_feature_weighting=True,
        global_optimizer="lshade",
        lshade=LSHADEConfig(init_pop_size=10, min_pop_size=4, max_generations=12),
        seed=42,
    )
    labels_a, probs_a = RegimeMeshModel(cfg_a).fit_rolling_causal(
        x, window_size=window_size, refit_step=refit_step
    )
    m_a = evaluate_regime_predictions(y_true[window_size:], labels_a[window_size:])
    print(
        f"OOS Accuracy: {m_a.accuracy:.3f} | Switches: {m_a.switches_pred} "
        f"(True: {m_a.switches_true}, Ratio: {m_a.switch_ratio:.2f}x)"
    )
    print(f"Sample soft probabilities (last 3 steps):\n{np.round(probs_a[-3:], 3)}\n")

    print("=== 2. Option C: Heterogeneous Ensemble (Wasserstein HMM x Robust Fuzzy Jump) ===")
    cfg_c = EnsembleConfig(
        n_regimes=3,
        alpha=0.5,
        jm=RegimeMeshConfig(
            n_regimes=3,
            jump_penalty=2.0,
            fuzziness=1.5,
            loss_name="tukey",
            global_optimizer="multistart_irls",
            seed=42,
        ),
        hmm=WassersteinHMMConfig(
            n_regimes=3,
            covariance_type="diag",
            cov_reg=0.05,
            max_iter=25,
            n_init=2,
            seed=42,
        ),
        seed=42,
    )
    ens = HeterogeneousRegimeEnsemble(cfg_c).fit_rolling_causal(
        x, window_size=window_size, refit_step=refit_step
    )
    m_c = evaluate_regime_predictions(y_true[window_size:], ens.labels[window_size:])
    conf_oos = ens.confidence[window_size:]
    agree_rate = float(np.mean(ens.agreement[window_size:]))
    gates = apply_confidence_gate(conf_oos, high_thresh=0.7, low_thresh=0.4)
    print(
        f"OOS Accuracy: {m_c.accuracy:.3f} | Switches: {m_c.switches_pred} "
        f"(Ratio: {m_c.switch_ratio:.2f}x) | Model Agreement: {agree_rate:.1%}"
    )
    print(
        f"Confidence mean: {float(np.mean(conf_oos)):.3f} | "
        f"Avg 3-tier gate scale: {float(np.mean(gates)):.3f}"
    )


if __name__ == "__main__":
    main()

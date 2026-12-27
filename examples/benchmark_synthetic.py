"""Benchmark comparing Option A (RegimeMesh: L-SHADE x Robust Fuzzy Jump) vs baselines.

Evaluates both:
  1. Offline / Full-window regime recovery (with noise features + fat-tail outliers)
  2. Strictly Causal Walk-Forward OOS regime identification (zero lookahead)

Requirements:
    pip install -e ".[examples]"

Usage:
    python examples/benchmark_synthetic.py
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from regimemesh import LSHADEConfig, RegimeMeshConfig, RegimeMeshModel
from regimemesh.evaluation import evaluate_regime_predictions, generate_synthetic_regime_series


def run_benchmark(n_runs: int = 3) -> None:
    print("RegimeMesh Benchmark (Synthetic 12D Financial Regimes: 6 informative + 6 noise + 4% outliers)\n")

    configs = {
        "KMeans (static L2)": None,
        "StaticRobust (no jump)": RegimeMeshConfig(
            n_regimes=3,
            jump_penalty=0.0,
            fuzziness=1.0,
            loss_name="tukey",
            use_feature_weighting=False,
            global_optimizer="multistart_irls",
        ),
        "HardJump-L2 (standard JM)": RegimeMeshConfig(
            n_regimes=3,
            jump_penalty=1.0,
            fuzziness=1.0,
            loss_name="l2",
            use_feature_weighting=False,
            global_optimizer="multistart_irls",
        ),
        "RegimeMesh (Option A)": RegimeMeshConfig(
            n_regimes=3,
            jump_penalty=1.0,
            fuzziness=1.5,
            loss_name="tukey",
            use_feature_weighting=True,
            weight_reg=1.0,
            global_optimizer="lshade",
            lshade=LSHADEConfig(init_pop_size=14, min_pop_size=6, max_generations=18, local_search_period=6),
        ),
    }

    print("=== 1. Offline Regime Recovery (T=600, 3-run mean) ===")
    print(f"{'Method':<28} {'Accuracy':>9} {'Switches':>10} {'TrueSw':>8} {'SwRatio':>8} {'Time(s)':>8}")
    print("-" * 76)

    for name, cfg in configs.items():
        accs, sws, tsws, ratios, times = [], [], [], [], []
        for r in range(n_runs):
            x, y = generate_synthetic_regime_series(n_steps=600, n_noise_features=6, outlier_rate=0.04, seed=100 + r)
            t0 = time.perf_counter()
            if cfg is None:
                xs = StandardScaler().fit_transform(x)
                pred = KMeans(n_clusters=3, n_init=10, random_state=100 + r).fit_predict(xs)
            else:
                run_cfg = RegimeMeshConfig(**{**cfg.__dict__, "seed": 100 + r})
                res = RegimeMeshModel(run_cfg).fit(x)
                pred = res.labels
            times.append(time.perf_counter() - t0)
            m = evaluate_regime_predictions(y, pred)
            accs.append(m.accuracy)
            sws.append(m.switches_pred)
            tsws.append(m.switches_true)
            ratios.append(m.switch_ratio)

        print(
            f"{name:<28} {np.mean(accs):>9.4f} {np.mean(sws):>10.1f} "
            f"{np.mean(tsws):>8.1f} {np.mean(ratios):>8.2f}x {np.mean(times):>8.2f}"
        )

    print("\n=== 2. Strictly Causal Walk-Forward OOS (T=700, window=250, refit=50, 2-run mean) ===")
    print(f"{'Method':<28} {'OOS Acc':>9} {'Switches':>10} {'TrueSw':>8} {'SwRatio':>8} {'Time(s)':>8}")
    print("-" * 76)

    for name in ["HardJump-L2 (standard JM)", "RegimeMesh (Option A)"]:
        cfg = configs[name]
        assert cfg is not None
        accs, sws, tsws, ratios, times = [], [], [], [], []
        for r in range(2):
            x, y = generate_synthetic_regime_series(n_steps=700, n_noise_features=6, outlier_rate=0.04, seed=200 + r)
            run_cfg = RegimeMeshConfig(**{**cfg.__dict__, "seed": 200 + r})
            t0 = time.perf_counter()
            oos_labels, _ = RegimeMeshModel(run_cfg).fit_rolling_causal(x, window_size=250, refit_step=50)
            times.append(time.perf_counter() - t0)
            m = evaluate_regime_predictions(y, oos_labels)
            accs.append(m.accuracy)
            sws.append(m.switches_pred)
            tsws.append(m.switches_true)
            ratios.append(m.switch_ratio)

        print(
            f"{name:<28} {np.mean(accs):>9.4f} {np.mean(sws):>10.1f} "
            f"{np.mean(tsws):>8.1f} {np.mean(ratios):>8.2f}x {np.mean(times):>8.2f}"
        )


if __name__ == "__main__":
    run_benchmark()

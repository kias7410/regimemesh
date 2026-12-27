"""Public market quickstart using yfinance (no local database required).

Downloads daily public market series (S&P 500, VIX, US 10Y yield, USD/JPY),
constructs strictly causal features, runs RegimeMesh Option C
(Wasserstein HMM x Robust Fuzzy Jump Ensemble), and plots regimes + confidence.

Requirements:
    pip install -e ".[examples]"

Usage:
    python examples/quickstart_yfinance.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

from regimemesh import (
    EnsembleConfig,
    HeterogeneousRegimeEnsemble,
    RegimeMeshConfig,
    WassersteinHMMConfig,
    apply_confidence_gate,
)


def _download_close(ticker: str, start: str, end: str) -> pd.Series:
    df = yf.download(ticker, start=start, end=end, interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"Failed to download {ticker} from yfinance.")
    if isinstance(df.columns, pd.MultiIndex):
        s = df["Close"].iloc[:, 0] if "Close" in df.columns.get_level_values(0) else df.iloc[:, 0]
    else:
        s = df["Close"] if "Close" in df.columns else df.iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce").dropna()
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def build_causal_features(start: str = "2018-01-01", end: str = "2026-01-01") -> tuple[pd.DataFrame, pd.Series]:
    """Build strictly causal market + macro features on the S&P 500 calendar."""
    spx = _download_close("^GSPC", start, end)
    vix = _download_close("^VIX", start, end)
    tnx = _download_close("^TNX", start, end)
    usdjpy = _download_close("JPY=X", start, end)

    df = pd.DataFrame(index=spx.index)
    ret_1d = spx.pct_change()
    df["spx_ret_20d"] = spx.pct_change(20)
    df["spx_dist_sma25"] = spx / spx.rolling(25).mean() - 1.0
    df["spx_dist_sma75"] = spx / spx.rolling(75).mean() - 1.0
    df["spx_vol_20d"] = ret_1d.rolling(20).std() * np.sqrt(252.0)
    df["spx_dd_60d"] = spx / spx.rolling(60).max() - 1.0

    # Align cross-market series causally using backward asof (previous or same close for US tickers)
    vix_aligned = vix.reindex(spx.index).ffill()
    tnx_aligned = tnx.reindex(spx.index).ffill()
    # FX shifted by 1 business day to guarantee zero intraday lookahead
    fx_aligned = usdjpy.reindex(spx.index).ffill().shift(1)

    df["vix_level"] = vix_aligned
    df["vix_ratio_sma20"] = vix_aligned / vix_aligned.rolling(20).mean()
    df["tnx_chg_20d"] = tnx_aligned.diff(20)
    df["usdjpy_ret_20d"] = fx_aligned.pct_change(20)

    valid = df.dropna()
    return valid, spx.loc[valid.index]


def main() -> None:
    parser = argparse.ArgumentParser(description="RegimeMesh Option C quickstart with yfinance")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument("--n-regimes", type=int, default=2)
    parser.add_argument("--window", type=int, default=250)
    parser.add_argument("--refit-step", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("regimemesh_yfinance_demo.png"))
    args = parser.parse_args()

    print(f"Downloading public market data ({args.start} .. {args.end})...")
    feats, spx = build_causal_features(args.start, args.end)
    x = feats.to_numpy(dtype=np.float64)

    cfg = EnsembleConfig(
        n_regimes=args.n_regimes,
        alpha=0.5,
        jm=RegimeMeshConfig(
            n_regimes=args.n_regimes,
            jump_penalty=2.0,
            fuzziness=1.5,
            loss_name="tukey",
            global_optimizer="multistart_irls",
            seed=42,
        ),
        hmm=WassersteinHMMConfig(
            n_regimes=args.n_regimes,
            covariance_type="diag",
            cov_reg=0.05,
            sticky_prior=10.0,
            max_iter=25,
            n_init=2,
            seed=42,
        ),
        seed=42,
    )

    print(f"Running strictly causal Option C (T={len(x)}, d={x.shape[1]}, K={args.n_regimes})...")
    res = HeterogeneousRegimeEnsemble(cfg).fit_rolling_causal(
        x, window_size=args.window, refit_step=args.refit_step
    )

    oos_idx = feats.index[args.window :]
    spx_oos = spx.iloc[args.window :]
    labels_oos = res.labels[args.window :]
    conf_oos = res.confidence[args.window :]
    agree_oos = res.agreement[args.window :]
    gates = apply_confidence_gate(conf_oos, high_thresh=0.7, low_thresh=0.4)

    # Next-day return separation (signal at t -> return at t+1)
    next_ret = spx_oos.pct_change().shift(-1).dropna()
    agree_ret = next_ret[agree_oos[:-1]]
    disagree_ret = next_ret[~agree_oos[:-1]]
    print(f"OOS period: {oos_idx[0].date()} .. {oos_idx[-1].date()} ({len(oos_idx)} trading days)")
    print(f"Model agreement rate: {float(np.mean(agree_oos)):.1%}")
    print(f"  Agreement next-day ann. return:    {agree_ret.mean() * 252:+.2%}")
    print(f"  Disagreement next-day ann. return: {disagree_ret.mean() * 252:+.2%}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax1.plot(oos_idx, spx_oos.values, color="#1f2937", lw=1.2, label="S&P 500")
    palette = ["#10b981", "#ef4444", "#f59e0b"]
    for k in range(args.n_regimes):
        mask = labels_oos == k
        ax1.fill_between(
            oos_idx,
            spx_oos.min() * 0.95,
            spx_oos.max() * 1.05,
            where=mask,
            color=palette[k % len(palette)],
            alpha=0.14,
            label=f"Regime {k}",
        )
    ax1.set_title("RegimeMesh Option C (Strictly Causal Walk-Forward OOS)")
    ax1.set_ylabel("Index Level")
    ax1.legend(loc="upper left", ncol=args.n_regimes + 1)
    ax1.grid(alpha=0.25)

    ax2.plot(oos_idx, conf_oos, color="#2563eb", lw=1.0, label="TV Confidence (JM vs HMM)")
    ax2.plot(oos_idx, gates, color="#7c3aed", lw=0.9, ls="--", alpha=0.8, label="3-Tier Confidence Gate")
    ax2.axhline(0.7, color="gray", lw=0.7, ls=":")
    ax2.axhline(0.4, color="gray", lw=0.7, ls=":")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("Confidence / Scale")
    ax2.legend(loc="lower left")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Saved chart to {args.out}")


if __name__ == "__main__":
    main()

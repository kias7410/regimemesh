# RegimeMesh

[![CI](https://github.com/kias7410/regimemesh/actions/workflows/ci.yml/badge.svg)](https://github.com/kias7410/regimemesh/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**[English README](README.md)**

**RegimeMesh** は、多次元金融市場のレジーム（相場局面）識別に向けた、軽量・プラガブル・厳密因果（Zero-Lookahead）なハイブリッド・クラスタリングフレームワークです。

- **純粋 NumPy + SciPy コア**: 重い機械学習フレームワークに依存せず、`numpy>=1.24` と `scipy>=1.10` のみで動作します（純粋 NumPy SVD 版の `CausalPCA` を含む）。
- **未来データ改変不変テストによるゼロ・ルックアヘッド保証**: すべてのローリング推論APIおよび第6層オーバーレイについて、`X[t_cut:]` に極端なショックを加えても `t < t_cut` の推論結果が完全一致することを自動テストで検証しています。
- **6層プラガブル・アーキテクチャ（4層コア ＋ オプショナル2層）**:
  - **コア層（第1〜4層）**: 前処理・表現変換（`CausalRobustScaler`, `CausalPCA`）→ ロバスト損失・状態別特徴重み（`l2`/`huber`/`tukey`）→ 時間割当てDP・ハンガリアン法ID追跡 → 単体パラダイム推定（**Core（局面判定）** `RegimeMeshModel`, `WassersteinHMM`, `SlicedWassersteinJumpModel`）。
  - **オプショナル第5層（`regimemesh.meta`）**: 下位モデルの種類を隠蔽する統一契約 `RegimeSignal`、統合エンジン（**Tail（急変検知）** `MultiViewRegimeModel`、**Gate（確信ゲート）** `HeterogeneousRegimeEnsemble`）、因果ストレス順序付け（`causal_stress_order`）、不確実性・健全性評価（`compute_tv_confidence`, `compute_normalized_entropy`, `check_signal_validity`）。
  - **オプショナル第6層（`regimemesh.control`）**: 意思決定ゲートとリスクオーバーレイ（`apply_confidence_gate`, `apply_continuous_confidence_gate`, `probs_to_exposure`, `apply_asymmetric_hysteresis`, `apply_safe_fallback`, `apply_vol_target_overlay`）。

---

## インストール

```bash
# コアライブラリのみ（NumPy + SciPy）
pip install git+https://github.com/kias7410/regimemesh.git

# ローカル開発・テスト
git clone https://github.com/kias7410/regimemesh.git
cd regimemesh
pip install -e ".[dev]"

# 公開市場デモ用の追加依存（pandas, matplotlib, yfinance, scikit-learn）
pip install -e ".[examples]"
```

---

## クイックスタート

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

# 合成10次元金融レジーム（有効6次元＋ノイズ4次元＋外れ値4%）
X, _ = generate_synthetic_regime_series(n_steps=500, n_noise_features=4, outlier_rate=0.04, seed=42)

cfg = EnsembleConfig(
    n_regimes=3,
    alpha=0.5,
    jm=RegimeMeshConfig(n_regimes=3, jump_penalty=2.0, fuzziness=1.5, loss_name="tukey", seed=42),
    hmm=WassersteinHMMConfig(n_regimes=3, covariance_type="diag", cov_reg=0.05, seed=42),
    seed=42,
)

# 厳密因果ローリング推論（ルックアヘッドゼロ）
res = HeterogeneousRegimeEnsemble(cfg).fit_rolling_causal(X, window_size=200, refit_step=25)
gate_scales = apply_confidence_gate(res.confidence[200:], high_thresh=0.7, low_thresh=0.4)
print("OOS 平均信頼度:", round(float(np.mean(res.confidence[200:])), 3))
```

テストおよび同梱デモの実行：

```bash
pytest -v                               # 15件の単体・未来改変不変テスト
python examples/quickstart_synthetic.py # 外部データ不要の最小デモ
python examples/quickstart_yfinance.py  # yfinance公開データによるデモ（要 .[examples]）
python examples/benchmark_synthetic.py  # Core vs KMeans / HardJump ベンチマーク
```

---

## 10年 Out-of-Sample（OOS）検証ハイライト（2016–2026）

日経平均（N225）およびマクロ・海外指標の10.64年間（**2,682営業日**、`2016-01-04`〜`2026-12-24`）を対象に、厳密因果アラインメント（`t` 終値確定シグナル → `t+1` リターン、片道コスト 10 bps、暴露範囲 `[0.2, 1.0]`）で **Gate**（`HeterogeneousRegimeEnsemble`, `K=3` ＋ 500日ローリング逐次PCA 4主成分）を検証しました。

| 戦略 | CAGR (%) | AnnVol (%) | Sharpe | MaxDD (%) | Calmar | AvgExp (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Benchmark (Buy & Hold) | 11.76 | 22.00 | 0.62 | -31.80 | 0.37 | 100.0 |
| Baseline (SMA200) | 5.81 | 15.84 | 0.44 | -29.87 | 0.19 | 75.0 |
| Ablation A (PCA + Wasserstein HMM) | 5.98 | 14.82 | 0.47 | -24.45 | 0.24 | 74.0 |
| Ablation B (PCA + Robust Fuzzy Jump) | 8.36 | 18.53 | 0.53 | -33.25 | 0.25 | 79.8 |
| **Proposed (RegimeMesh Gate)** | **6.15** | **12.43** | **0.54** | **-20.91** | **0.29** | **57.2** |
| **Proposed (RegimeMesh Cont.)** | **6.00** | **12.34** | **0.53** | **-18.26** | **0.33** | **57.8** |

![10年OOS 累積リターンとドローダウン](docs/assets/01_equity_and_drawdown.png)

### 主な実証知見（強みと限界）
- **ドローダウン抑制とモデル合意分離（`K=3 + 逐次PCA`）**: MaxDD を `-31.80%`（B&H）/ `-29.87%`（SMA200）から `-20.91%`（Gate）/ `-18.26%`（連続版）へ大幅に圧縮。異種パラダイム一致局面（`60.0%`）の翌日年率リターンは `+18.73%`（Sharpe `+0.94`）、不一致局面（`40.0%`）は `+5.76%`（Sharpe `+0.23`）と明確に分離。
- **上昇相場での機会損失（Cash Drag）**: 防御フィルターにより平均エクスポージャーが `57.2%` に抑えられるため、強い上昇相場では B&H の CAGR に劣後します。
- **`K=2` アブレーションの重要な注意点**: `K=2` に逐次PCA（4 PCs）を組み合わせるとモデル不一致が `17.6%` → `35.3%` へ倍増し、不一致局面の翌日Sharpeが `+1.05` に反転（急落後の反発期など）する現象を確認しました。一方、`K=2` の **PCAなし（12次元生特徴量）** では一致 `82.4%`（Sharpe `+0.67`）vs 不一致 `17.6%`（Sharpe `+0.32`）と健全な分離が維持されます。

詳細な検証結果と全5枚のチャートは [docs/oos_10y_evaluation.md](docs/oos_10y_evaluation.md)、設計思想・一次論文調査（9本）は [docs/architecture.md](docs/architecture.md) を参照してください。

---

## 免責事項

本ソフトウェアは**研究・教育目的のみ**で提供されており、投資助言や売買推奨を構成するものではありません。過去の OOS 検証結果は将来の運用成果を保証するものではありません。

## ライセンス

MIT License — 詳細は [LICENSE](LICENSE) をご覧ください。

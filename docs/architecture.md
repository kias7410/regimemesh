# RegimeMesh Architecture & Research Foundation

## 1. Design Philosophy: Six Pluggable Layers (4-Layer Core + 2 Optional Layers)

Classical clustering approaches for financial markets often treat observations as i.i.d., rely on outlier-sensitive L2 loss, and output hard assignments that chatter excessively under transaction costs. **RegimeMesh** decomposes regime identification into a **4-layer standalone core** plus **2 optional upper layers** so components can be combined or ablated cleanly under strictly causal walk-forward protocols:

### Core Layers (Standalone Single-Model Inference)

1. **Layer 1 — Preprocessing & Representation (`src/regimemesh/preprocess.py`)**:
   - `CausalRobustScaler`: Fits quantile Winsorization bounds and median/IQR scaling strictly on the training window `[t - W : t]` and clips out-of-sample shocks.
   - `CausalPCA`: Pure-NumPy SVD windowed PCA with `CausalRobustScaler` and eigenvector sign-flip alignment (`PCAFitDiagnostics`) to prevent sign reversals across rolling refits.
2. **Layer 2 — Robust Loss & Feature Weighting (`src/regimemesh/losses.py`)**:
   - Supports `l2`, `huber`, and `tukey` (biweight) losses with IRLS weights (zeroing extreme crash/spike residuals) and state-conditional feature weights $w_{k,j}$.
3. **Layer 3 — Temporal Assignment & Identity Tracking (`src/regimemesh/temporal.py`)**:
   - Exact Viterbi dynamic programming (`viterbi_jump_assign`), continuous soft-membership fuzzy DP (`fuzzy_jump_assign`), strictly causal online forward DP (`causal_online_step`), and raw-space Hungarian template alignment (`align_regimes_hungarian`) to prevent regime label switching across rolling refits.
4. **Layer 4 — Single-Paradigm Estimators (`src/regimemesh/optimizers/`, `src/regimemesh/views/`)**:
   - **Option A (`RegimeMeshModel`)**: `LSHADEEngine` (external archive, LPSR, stagnation restart) combined with `IRLSJumpLocalSearch`.
   - **`WassersteinHMM`**: Generative Gaussian HMM with Rabiner-scaled Forward-Backward EM, sticky Dirichlet prior, Bures-Wasserstein 2-Wasserstein tracking, and strictly causal forward-only filtering.
   - **`SlicedWassersteinJumpModel`**: Rolling empirical distribution distance clustering via 1D random projections.

### Optional Upper Layers (Loosely Coupled via `RegimeSignal`)

5. **Layer 5 — Ensemble Fusion & Meta-Evaluation (`src/regimemesh/meta/`)**:
   - `signal.py`: Unified output contract **`RegimeSignal`** (`probs`, `labels`, `confidence`, `entropy`, `is_valid`, `p_stress`, `agreement`, `tail_score`) decoupling inference paradigms from downstream control.
   - `fusion.py`: Multi-view fusion (**Option B** `MultiViewRegimeModel`) and heterogeneous paradigm ensemble (**Option C** `HeterogeneousRegimeEnsemble`) — also re-exported from `regimemesh.optimizers` for backward compatibility.
   - `semantics.py`: Strictly causal economic state ordering (`causal_stress_order`) mapping raw cluster IDs to Calm → Stress ranks using training-window features only.
   - `uncertainty.py`: Cross-paradigm Total Variation confidence (`compute_tv_confidence`), normalized Shannon entropy (`compute_normalized_entropy`), and finite/normalization checks (`check_signal_validity`).
6. **Layer 6 — Decision Gating & Risk Overlay (`src/regimemesh/control/`)**:
   - `gates.py`: 3-tier confidence gate (`apply_confidence_gate`) and continuous linear gate (`apply_continuous_confidence_gate`).
   - `sizing.py`: Stress-probability exposure mapping (`probs_to_exposure`) and optional causal volatility-targeting multiplier (`apply_vol_target_overlay`).
   - `hysteresis.py`: Strictly causal asymmetric exposure filter (`apply_asymmetric_hysteresis`: immediate risk-off, consecutive-day confirmation for risk-on).
   - `fallback.py`: Circuit breaker / safe fallback (`apply_safe_fallback` with `"fixed"` and `"hold_last"` modes) for invalid or non-finite signals.

---

## 2. Literature Foundation (2023–2026)

### Core Techniques Integrated

| Paper | Year | Core Technique | Role in RegimeMesh |
| :--- | :-: | :--- | :--- |
| Shu, Yu, Mulvey ([arXiv:2402.05272](https://arxiv.org/abs/2402.05272)) | 2024 | **Statistical Jump Model (JM)**: Transition penalty $\lambda$ suppresses chatter and improves Sharpe & MaxDD | Temporal DP core (Viterbi + causal online forward DP) |
| Cortese, Pievatolo, Alessi ([arXiv:2509.26029](https://arxiv.org/abs/2509.26029)) | 2025 | **Fuzzy Jump Model (FJM)**: Soft membership $p_{t,k} \in [0, 1]$ captures regime boundary uncertainty | Soft probability output for continuous sizing |
| Cortese & Farcomeni ([arXiv:2606.13146](https://arxiv.org/abs/2606.13146)) | 2026 | **Robust State-Conditional Feature-Weighted JM**: Tukey biweight loss + state-specific feature weights $w_{k,j}$ | Outlier-robust loss & feature-weighting layer |
| Luan & Hamp ([arXiv:2310.01285](https://arxiv.org/abs/2310.01285)) | 2023/2025 | **Sliced Wasserstein k-means (sWk-means)**: Optimal transport distance between rolling empirical distributions | **Option B** multi-view distribution distance module |
| Boukardagha ([arXiv:2603.04441](https://arxiv.org/abs/2603.04441)) | 2026 | **Wasserstein HMM**: Strictly causal rolling HMM + 2-Wasserstein template tracking | Hungarian identity tracking & **Option C** generative branch |
| Chauhan, Trivedi, Shivani ([arXiv:2409.15994](https://arxiv.org/abs/2409.15994)) | 2024 | **mLSHADE-RL**: Success-history adaptation, external archive, LPSR, stagnation restart, local search | Global search engine in Option A |
| Matanga, Sun, Wang ([arXiv:2511.17571](https://arxiv.org/abs/2511.17571)) | 2025 | **TImPSO**: Limits of Euclidean-only swarm clustering and topology diversity | Motivation for moving beyond classical PSO/GSA |

### Counter-Evidence & Failure Conditions (Design Guardrails)

| Paper | Year | Documented Failure Mode | Mitigation in RegimeMesh |
| :--- | :-: | :--- | :--- |
| Supriadi & Siswoyo ([arXiv:2610.27751](https://arxiv.org/abs/2610.27751)) | 2026 | Subsample starvation ($T_k < N$) and high switch chatter degrade net performance under transaction costs | Keep $K$ small ($K \in \{2, 3\}$), tune $\lambda$ causally, and monitor Switch Ratio |
| Han & Qu ([arXiv:2611.39172](https://arxiv.org/abs/2611.39172)) | 2026 | **FinRegimeBench**: Evaluation protocol choices can invert rankings; complex representations often fail to beat simple volatility/trend rules across periods | Mandatory future-mutation invariance tests and direct comparison against simple baselines (e.g., SMA200) at realistic transaction costs |

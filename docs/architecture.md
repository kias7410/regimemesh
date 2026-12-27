# RegimeMesh Architecture & Research Foundation

## 1. Design Philosophy: Four Pluggable Layers

Classical clustering approaches for financial markets often treat observations as i.i.d., rely on outlier-sensitive L2 loss, and output hard assignments that chatter excessively under transaction costs. **RegimeMesh** decomposes regime identification into four independent, pluggable layers so components can be ablated cleanly under strictly causal walk-forward protocols:

1. **Preprocessing (`src/regimemesh/preprocess.py`)**:
   - `CausalRobustScaler`: Fits quantile Winsorization bounds and median/IQR scaling strictly on the training window `[t - W : t]` and clips out-of-sample shocks.
2. **Robust Loss & Feature Weighting (`src/regimemesh/losses.py`)**:
   - Supports `l2`, `huber`, and `tukey` (biweight) losses with IRLS weights (zeroing extreme crash/spike residuals) and state-conditional feature weights $w_{k,j}$.
3. **Temporal Assignment & Identity Tracking (`src/regimemesh/temporal.py`)**:
   - Exact Viterbi dynamic programming (`viterbi_jump_assign`), continuous soft-membership fuzzy DP (`fuzzy_jump_assign`), strictly causal online forward DP (`causal_online_step`), and raw-space Hungarian template alignment (`align_regimes_hungarian`) to prevent regime label switching across rolling refits.
4. **Optimization & Paradigm Engines (`src/regimemesh/optimizers/`, `src/regimemesh/views/`)**:
   - **Option A (`RegimeMeshModel`)**: `LSHADEEngine` (external archive, LPSR, stagnation restart) combined with `IRLSJumpLocalSearch`.
   - **Option B (`MultiViewRegimeModel`)**: Combines Option A (point features) with `SlicedWassersteinJumpModel` (rolling empirical distribution distances via 1D random projections), supporting symmetric or asymmetric raw-return inputs.
   - **Option C (`HeterogeneousRegimeEnsemble`)**: Combines Option A (discriminative) and `WassersteinHMM` (generative Gaussian HMM with Rabiner-scaled Forward-Backward EM, sticky Dirichlet prior, Bures-Wasserstein 2-Wasserstein tracking, and strictly causal forward-only filtering). Outputs Total Variation confidence `confidence_t = 1 - 0.5 * ||P_JM - P_HMM||_1` and a 3-tier gate (`apply_confidence_gate`).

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

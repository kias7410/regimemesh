"""Unit, robustness, and strict zero-lookahead leakage tests for RegimeMesh."""

from __future__ import annotations

import unittest

import numpy as np

from regimemesh import (
    CausalPCA,
    CausalRobustScaler,
    EnsembleConfig,
    HeterogeneousRegimeEnsemble,
    LSHADEConfig,
    MultiViewConfig,
    MultiViewRegimeModel,
    RegimeMeshConfig,
    RegimeMeshModel,
    RegimeSignal,
    SlicedWassersteinConfig,
    SlicedWassersteinJumpModel,
    WassersteinHMM,
    WassersteinHMMConfig,
    align_hmm_wasserstein,
    align_regimes_hungarian,
    apply_asymmetric_hysteresis,
    apply_confidence_gate,
    apply_continuous_confidence_gate,
    apply_safe_fallback,
    apply_vol_target_overlay,
    bures_wasserstein_sq,
    causal_online_step,
    causal_stress_order,
    compute_normalized_entropy,
    evaluate_loss_and_weights,
    fuzzy_jump_assign,
    probs_to_exposure,
    viterbi_jump_assign,
)
from regimemesh.evaluation import (
    count_switches,
    evaluate_regime_predictions,
    generate_synthetic_regime_series,
)


class TestRegimeMeshCore(unittest.TestCase):
    def test_tukey_loss_zeroes_extreme_outliers(self) -> None:
        r = np.array([0.0, 1.0, 4.0, 20.0])
        loss, weights = evaluate_loss_and_weights(r, loss_name="tukey", tukey_c=4.685)
        self.assertAlmostEqual(weights[0], 1.0)
        self.assertGreater(weights[1], 0.5)
        self.assertEqual(weights[3], 0.0)  # Outlier receives zero IRLS weight
        self.assertAlmostEqual(loss[3], (4.685 ** 2) / 6.0)

    def test_viterbi_jump_reduces_chatter(self) -> None:
        # 2 states: mostly state 0, with a single noisy spike at t=5 favoring state 1
        loss_mat = np.tile([0.1, 1.0], (10, 1))
        loss_mat[5] = [1.0, 0.1]

        s_no_jump, _ = viterbi_jump_assign(loss_mat, jump_penalty=0.0)
        s_with_jump, _ = viterbi_jump_assign(loss_mat, jump_penalty=2.0)

        self.assertEqual(count_switches(s_no_jump), 2)
        self.assertEqual(count_switches(s_with_jump), 0)

    def test_hungarian_alignment_recovers_template_order(self) -> None:
        ref = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        permuted = np.array([[0.1, 2.1], [-0.1, 0.1], [1.9, -0.1]])
        weights = np.array([[0.1, 0.9], [0.5, 0.5], [0.8, 0.2]])
        perm, aligned_c, aligned_w = align_regimes_hungarian(permuted, ref, weights)
        self.assertEqual(perm.tolist(), [1, 2, 0])
        np.testing.assert_allclose(aligned_c[0], permuted[1])
        assert aligned_w is not None
        np.testing.assert_allclose(aligned_w[0], weights[1])

    def test_causal_robust_scaler_clips_future_outliers(self) -> None:
        rng = np.random.default_rng(0)
        train = rng.normal(0.0, 1.0, size=(200, 4))
        scaler = CausalRobustScaler().fit(train)
        extreme = np.array([[1000.0, -1000.0, 0.0, 1.0]])
        transformed = scaler.transform(extreme)
        self.assertTrue(np.all(np.abs(transformed) <= scaler.clip_value))

    def test_strictly_causal_no_lookahead(self) -> None:
        """Mutating future observations X[t_cut:] MUST NOT alter predictions at t < t_cut."""
        x, _ = generate_synthetic_regime_series(n_steps=260, n_noise_features=4, outlier_rate=0.03, seed=7)
        x_mutated = x.copy()
        t_cut = 210
        x_mutated[t_cut:] += 50.0  # Massive future shock

        cfg = RegimeMeshConfig(
            n_regimes=3,
            jump_penalty=2.0,
            fuzziness=1.5,
            loss_name="tukey",
            global_optimizer="lshade",
            lshade=LSHADEConfig(init_pop_size=8, min_pop_size=4, max_generations=6),
            seed=42,
        )

        # 1. predict_causal invariance
        model = RegimeMeshModel(cfg)
        model.fit(x[:160])
        lbl1, prob1 = model.predict_causal(x[160:])
        lbl2, prob2 = model.predict_causal(x_mutated[160:])
        cut_rel = t_cut - 160
        np.testing.assert_array_equal(lbl1[:cut_rel], lbl2[:cut_rel])
        np.testing.assert_allclose(prob1[:cut_rel], prob2[:cut_rel])

        # 2. fit_rolling_causal invariance
        r_lbl1, r_prob1 = RegimeMeshModel(cfg).fit_rolling_causal(x, window_size=150, refit_step=30)
        r_lbl2, r_prob2 = RegimeMeshModel(cfg).fit_rolling_causal(x_mutated, window_size=150, refit_step=30)
        np.testing.assert_array_equal(r_lbl1[:t_cut], r_lbl2[:t_cut])
        np.testing.assert_allclose(r_prob1[150:t_cut], r_prob2[150:t_cut])

    def test_option_a_outperforms_static_chatter_on_synthetic_regimes(self) -> None:
        x, y = generate_synthetic_regime_series(n_steps=400, n_noise_features=6, outlier_rate=0.04, seed=42)
        cfg = RegimeMeshConfig(
            n_regimes=3,
            jump_penalty=2.5,
            fuzziness=1.5,
            loss_name="tukey",
            use_feature_weighting=True,
            global_optimizer="lshade",
            lshade=LSHADEConfig(init_pop_size=10, min_pop_size=4, max_generations=10),
            seed=42,
        )
        res = RegimeMeshModel(cfg).fit(x)
        metrics = evaluate_regime_predictions(y, res.labels)
        self.assertGreater(metrics.accuracy, 0.80)
        # Switch ratio should stay well controlled (no erratic chatter)
        self.assertLess(metrics.switch_ratio, 3.0)

    def test_soft_probabilities_are_non_degenerate(self) -> None:
        """Fuzzy assignment and causal online inference must produce continuous probabilities when m > 1."""
        loss_mat = np.array(
            [
                [0.4, 0.9],
                [0.5, 0.7],
                [0.7, 0.5],
                [0.9, 0.4],
            ],
            dtype=np.float64,
        )
        probs_fuzzy, _ = fuzzy_jump_assign(loss_mat, jump_penalty=1.0, fuzziness=1.5)
        self.assertTrue(np.all(probs_fuzzy > 0.0) and np.all(probs_fuzzy < 1.0))
        # Boundary/transition rows should carry meaningful soft uncertainty (not collapsed to one-hot)
        self.assertTrue(np.any((probs_fuzzy > 0.02) & (probs_fuzzy < 0.98)))
        np.testing.assert_allclose(np.sum(probs_fuzzy, axis=1), 1.0)

        # Causal online step: soft (m=1.5) vs hard (m=1.0)
        p_soft, dp = causal_online_step(np.array([0.4, 0.9]), prev_dp=None, jump_penalty=2.0, fuzziness=1.5)
        self.assertGreater(p_soft[0], 0.5)
        self.assertGreater(p_soft[1], 0.05)
        self.assertLess(p_soft[0], 0.99)
        p_next, _ = causal_online_step(np.array([0.9, 0.4]), prev_dp=dp, jump_penalty=2.0, fuzziness=1.5)
        self.assertGreater(p_next[1], p_soft[1])

        p_hard, _ = causal_online_step(np.array([0.4, 0.9]), prev_dp=None, jump_penalty=2.0, fuzziness=1.0)
        np.testing.assert_array_equal(p_hard, np.array([1.0, 0.0]))

    def test_raw_space_hungarian_alignment_resists_scale_shift(self) -> None:
        """Raw-space template alignment preserves regime identity even when window median/IQR shifts."""
        rng = np.random.default_rng(123)
        # Window 1: 70% calm (mean 0), 30% stress (mean 5)
        w1 = np.vstack([rng.normal(0.0, 0.5, (140, 3)), rng.normal(5.0, 0.5, (60, 3))])
        # Window 2: 30% calm (mean 0), 70% stress (mean 5) -> median flips from ~0 to ~5!
        w2 = np.vstack([rng.normal(0.0, 0.5, (60, 3)), rng.normal(5.0, 0.5, (140, 3))])

        cfg = RegimeMeshConfig(
            n_regimes=2,
            jump_penalty=2.0,
            fuzziness=1.5,
            loss_name="tukey",
            global_optimizer="multistart_irls",
            seed=42,
        )
        res1 = RegimeMeshModel(cfg).fit(w1)
        assert res1.centroids_raw is not None
        res2 = RegimeMeshModel(cfg).fit(
            w2, reference_centroids=res1.centroids_raw, reference_in_raw_space=True
        )
        assert res2.centroids_raw is not None
        # Each regime should remain closest to its own raw-space counterpart (distance < 1.5, not ~5.0)
        dists = np.linalg.norm(res2.centroids_raw - res1.centroids_raw, axis=1)
        self.assertTrue(np.all(dists < 1.5), f"Unexpected raw-space centroid shift: {dists}")

    def test_sliced_wasserstein_separates_zero_mean_distribution_shift(self) -> None:
        """View 2 (Sliced Wasserstein) must separate regimes with identical mean but different variance/tails."""
        rng = np.random.default_rng(77)
        # Regime 0: tight Gaussian N(0, 0.3^2); Regime 1: wide/volatile N(0, 2.5^2); both have mean 0!
        seg1 = rng.normal(0.0, 0.3, size=(120, 4))
        seg2 = rng.normal(0.0, 2.5, size=(120, 4))
        seg3 = rng.normal(0.0, 0.3, size=(120, 4))
        x = np.vstack([seg1, seg2, seg3])
        y = np.array([0] * 120 + [1] * 120 + [0] * 120)

        sw_cfg = SlicedWassersteinConfig(
            n_regimes=2,
            window_len=15,
            n_projections=32,
            jump_penalty=2.0,
            fuzziness=1.5,
            loss_name="tukey",
            seed=42,
        )
        res = SlicedWassersteinJumpModel(sw_cfg).fit(x)
        metrics = evaluate_regime_predictions(y, res.labels)
        self.assertGreater(metrics.accuracy, 0.88)
        self.assertLessEqual(metrics.switches_pred, 6)

    def test_option_b_multiview_strictly_causal_no_lookahead(self) -> None:
        """Mutating future X[t_cut:] MUST NOT alter Option B (SW-Jump & MultiView) predictions at t < t_cut."""
        x, _ = generate_synthetic_regime_series(n_steps=260, n_noise_features=3, outlier_rate=0.03, seed=99)
        x_mut = x.copy()
        t_cut = 210
        x_mut[t_cut:] += 40.0

        # 1. SlicedWassersteinJumpModel rolling invariance
        sw_cfg = SlicedWassersteinConfig(
            n_regimes=2, window_len=12, n_projections=24, jump_penalty=2.0, fuzziness=1.5, seed=42
        )
        sw_l1, sw_p1 = SlicedWassersteinJumpModel(sw_cfg).fit_rolling_causal(x, window_size=150, refit_step=30)
        sw_l2, sw_p2 = SlicedWassersteinJumpModel(sw_cfg).fit_rolling_causal(x_mut, window_size=150, refit_step=30)
        np.testing.assert_array_equal(sw_l1[:t_cut], sw_l2[:t_cut])
        np.testing.assert_allclose(sw_p1[150:t_cut], sw_p2[150:t_cut])

        # 2. MultiViewRegimeModel invariance for both joint_dp and prob_blend
        for mode in ("joint_dp", "prob_blend"):
            mv_cfg = MultiViewConfig(
                n_regimes=2,
                alpha=0.6,
                fusion_mode=mode,
                joint_jump_penalty=2.0,
                joint_fuzziness=1.5,
                view1=RegimeMeshConfig(
                    n_regimes=2,
                    jump_penalty=2.0,
                    fuzziness=1.5,
                    global_optimizer="multistart_irls",
                    seed=42,
                ),
                view2=sw_cfg,
                seed=42,
            )
            l1, p1 = MultiViewRegimeModel(mv_cfg).fit_rolling_causal(x, window_size=150, refit_step=30)
            l2, p2 = MultiViewRegimeModel(mv_cfg).fit_rolling_causal(x_mut, window_size=150, refit_step=30)
            np.testing.assert_array_equal(l1[:t_cut], l2[:t_cut])
            np.testing.assert_allclose(p1[150:t_cut], p2[150:t_cut])
            # Soft probabilities must remain valid simplex distributions
            np.testing.assert_allclose(np.sum(p1[150:], axis=1), 1.0)

    def test_asymmetric_multiview_no_lookahead(self) -> None:
        """Asymmetric MultiView (d1 point features + d2 daily return features) preserves zero lookahead."""
        rng = np.random.default_rng(101)
        x_point, _ = generate_synthetic_regime_series(n_steps=240, n_noise_features=2, outlier_rate=0.02, seed=101)
        x_dist = rng.normal(0.0, 1.0, size=(240, 5))
        x_dist_mut = x_dist.copy()
        t_cut = 195
        x_dist_mut[t_cut:] += 25.0

        mv_cfg = MultiViewConfig(
            n_regimes=2,
            alpha=0.6,
            fusion_mode="joint_dp",
            joint_jump_penalty=2.0,
            joint_fuzziness=1.5,
            view1=RegimeMeshConfig(
                n_regimes=2, jump_penalty=2.0, fuzziness=1.5, global_optimizer="multistart_irls", seed=42
            ),
            view2=SlicedWassersteinConfig(
                n_regimes=2, window_len=10, n_projections=24, jump_penalty=2.0, fuzziness=1.5, seed=42
            ),
            seed=42,
        )
        l1, p1 = MultiViewRegimeModel(mv_cfg).fit_rolling_causal(
            x_point, x_dist_raw=x_dist, window_size=140, refit_step=30
        )
        l2, p2 = MultiViewRegimeModel(mv_cfg).fit_rolling_causal(
            x_point, x_dist_raw=x_dist_mut, window_size=140, refit_step=30
        )
        np.testing.assert_array_equal(l1[:t_cut], l2[:t_cut])
        np.testing.assert_allclose(p1[140:t_cut], p2[140:t_cut])

    def test_bures_wasserstein_exact_properties(self) -> None:
        """2-Wasserstein distance matches closed-form diagonal/full formulas and aligns permuted Gaussians."""
        mu1 = np.array([0.0, 1.0])
        mu2 = np.array([3.0, 1.0])
        var1 = np.array([1.0, 4.0])
        var2 = np.array([4.0, 1.0])
        # Exact W_2^2 = (3-0)^2 + (1-2)^2 + (2-1)^2 = 9 + 1 + 1 = 11.0
        d_diag = bures_wasserstein_sq(mu1, var1, mu2, var2)
        d_full = bures_wasserstein_sq(mu1, np.diag(var1), mu2, np.diag(var2))
        self.assertAlmostEqual(d_diag, 11.0, places=6)
        self.assertAlmostEqual(d_full, 11.0, places=6)
        self.assertAlmostEqual(bures_wasserstein_sq(mu1, var1, mu1, var1), 0.0, places=6)

        ref_m = np.array([[0.0, 0.0], [4.0, 0.0]])
        ref_c = np.array([[0.5, 0.5], [2.0, 2.0]])
        perm, aligned_m, _ = align_hmm_wasserstein(ref_m[::-1] + 0.1, ref_c[::-1], ref_m, ref_c)
        self.assertEqual(perm.tolist(), [1, 0])
        np.testing.assert_allclose(aligned_m[0], ref_m[0] + 0.1)

    def test_option_c_wasserstein_hmm_and_ensemble_no_lookahead(self) -> None:
        """Mutating future X[t_cut:] MUST NOT alter WassersteinHMM or Option C Ensemble at t < t_cut."""
        x, _ = generate_synthetic_regime_series(n_steps=250, n_noise_features=3, outlier_rate=0.03, seed=55)
        x_mut = x.copy()
        t_cut = 205
        x_mut[t_cut:] += 30.0

        hmm_cfg = WassersteinHMMConfig(
            n_regimes=2, covariance_type="diag", cov_reg=0.05, max_iter=20, n_init=2, seed=42
        )
        hl1, hp1 = WassersteinHMM(hmm_cfg).fit_rolling_causal(x, window_size=140, refit_step=30)
        hl2, hp2 = WassersteinHMM(hmm_cfg).fit_rolling_causal(x_mut, window_size=140, refit_step=30)
        np.testing.assert_array_equal(hl1[:t_cut], hl2[:t_cut])
        np.testing.assert_allclose(hp1[140:t_cut], hp2[140:t_cut])

        ens_cfg = EnsembleConfig(
            n_regimes=2,
            alpha=0.5,
            jm=RegimeMeshConfig(
                n_regimes=2, jump_penalty=2.0, fuzziness=1.5, global_optimizer="multistart_irls", seed=42
            ),
            hmm=hmm_cfg,
            seed=42,
        )
        e1 = HeterogeneousRegimeEnsemble(ens_cfg).fit_rolling_causal(x, window_size=140, refit_step=30)
        e2 = HeterogeneousRegimeEnsemble(ens_cfg).fit_rolling_causal(x_mut, window_size=140, refit_step=30)
        np.testing.assert_array_equal(e1.labels[:t_cut], e2.labels[:t_cut])
        np.testing.assert_allclose(e1.probs[140:t_cut], e2.probs[140:t_cut])
        np.testing.assert_allclose(e1.confidence[140:t_cut], e2.confidence[140:t_cut])

        # Verify confidence bounds and 3-tier gate
        valid_conf = e1.confidence[140:]
        self.assertTrue(np.all((valid_conf >= 0.0) & (valid_conf <= 1.0)))
        gates = apply_confidence_gate(np.array([0.85, 0.55, 0.25]))
        np.testing.assert_allclose(gates, np.array([1.0, 0.5, 0.2]))

    def test_six_layer_components_contract(self) -> None:
        """Layer 1 CausalPCA, Layer 5 RegimeSignal/semantics/entropy, and Layer 6 gates/sizing work cleanly."""
        rng = np.random.default_rng(7)
        x_tr = rng.normal(0.0, 1.0, size=(120, 6))
        x_te = rng.normal(0.0, 1.0, size=(20, 6))

        pca1 = CausalPCA(n_components=3, seed=42)
        z1, d1 = pca1.fit_transform(x_tr)
        self.assertEqual(z1.shape, (120, 3))
        z_te = pca1.transform(x_te)
        self.assertEqual(z_te.shape, (20, 3))

        # Sign-flip alignment keeps cosine similarity >= 0 against previous components
        _, d2 = CausalPCA(n_components=3, seed=42).fit_transform(x_tr, prev_components=-d1.components)
        self.assertTrue(np.all(d2.sign_flipped))
        self.assertTrue(np.all(d2.cosine_sim_prev >= 0.999))

        # Layer 5: RegimeSignal, entropy, validity, and causal_stress_order
        probs = np.array([[1.0, 0.0], [0.5, 0.5], [0.2, 0.8]])
        ent = compute_normalized_entropy(probs)
        self.assertAlmostEqual(ent[0], 0.0, places=6)
        self.assertAlmostEqual(ent[1], 1.0, places=6)

        sig = RegimeSignal.from_probs(probs)
        self.assertTrue(np.all(sig.is_valid))
        np.testing.assert_allclose(sig.confidence, 1.0 - ent)

        probs_bad = np.array([[np.nan, 0.5], [0.3, 0.3]])
        sig_bad = RegimeSignal.from_probs(probs_bad)
        self.assertFalse(np.any(sig_bad.is_valid))

        # State 1 has higher feature 0 (vol) and lower feature 1 (ret) -> stress_id == 1
        train_raw = np.array([[0.1, 1.0], [0.2, 0.8], [3.0, -2.0], [3.5, -2.5]])
        p_train = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        stress_id, rank_map = causal_stress_order(train_raw, p_train, positive_idx=(0,), negative_idx=(1,))
        self.assertEqual(stress_id, 1)
        np.testing.assert_array_equal(rank_map, np.array([0, 1]))

        # Layer 6: continuous gate and exposure sizing
        cont = apply_continuous_confidence_gate(np.array([0.0, 0.5, 1.0]), low_scale=0.2, high_scale=1.0)
        np.testing.assert_allclose(cont, np.array([0.2, 0.6, 1.0]))
        exp = probs_to_exposure(np.array([0.0, 1.0]), min_exp=0.5, max_exp=1.0, gate_scale=np.array([1.0, 0.5]))
        np.testing.assert_allclose(exp, np.array([1.0, 0.5]))

    def test_layer6_overlay_components_and_causality(self) -> None:
        """Asymmetric hysteresis, safe fallback, and vol targeting must be strictly causal."""
        # Immediate risk-off drop, delayed risk-on recovery (recovery_days=3)
        raw = np.array([1.0, 0.2, 0.8, 0.9, 0.2, 0.8, 0.9, 1.0])
        hyst = apply_asymmetric_hysteresis(raw, recovery_days=3)
        np.testing.assert_allclose(hyst, np.array([1.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.8]))

        # Causality check: mutating future entries must not alter t < t_cut
        raw_mut = raw.copy()
        raw_mut[5:] = 0.0
        np.testing.assert_allclose(
            apply_asymmetric_hysteresis(raw, recovery_days=3)[:5],
            apply_asymmetric_hysteresis(raw_mut, recovery_days=3)[:5],
        )

        # Safe fallback: fixed vs hold_last
        is_valid = np.array([False, True, False, True])
        x = np.array([0.9, 0.8, np.nan, 0.4])
        np.testing.assert_allclose(
            apply_safe_fallback(x, is_valid, fallback_scale=0.5, mode="fixed"),
            np.array([0.5, 0.8, 0.5, 0.4]),
        )
        np.testing.assert_allclose(
            apply_safe_fallback(x, is_valid, fallback_scale=0.5, mode="hold_last"),
            np.array([0.5, 0.8, 0.8, 0.4]),
        )

        # Volatility targeting: scales down high vol, caps at max_scale=1.0, ignores NaN vol
        vol = np.array([0.10, 0.30, 0.60, np.nan])
        vt = apply_vol_target_overlay(np.ones(4), vol, target_vol=0.15, min_scale=0.25, max_scale=1.0)
        np.testing.assert_allclose(vt, np.array([1.0, 0.5, 0.25, 1.0]))


if __name__ == "__main__":
    unittest.main()

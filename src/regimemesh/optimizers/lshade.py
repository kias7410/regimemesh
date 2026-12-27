"""L-SHADE global optimizer with external archive, LPSR, and stagnation restart.

Inspired by:
  - Tanabe & Fukunaga (2014), L-SHADE
  - Chauhan, Trivedi, Shivani (2024), mLSHADE-RL (arXiv:2409.15994)

Operates on centroid matrices (K, d) with Hungarian centroid alignment before mutation
so DE/current-to-pbest/1 differences are always taken between matching regimes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from ..temporal import align_regimes_hungarian


@dataclass
class LSHADEConfig:
    """Hyperparameters for L-SHADE global search over regime centroids."""

    init_pop_size: int = 18
    min_pop_size: int = 6
    max_generations: int = 25
    memory_size: int = 5
    p_best_rate: float = 0.25
    archive_ratio: float = 1.5
    stagnation_limit: int = 8
    local_search_period: int = 5
    local_search_elites: int = 2


class LSHADEEngine:
    """Self-adaptive L-SHADE engine with optional memetic local search hook."""

    def __init__(self, config: Optional[LSHADEConfig] = None, seed: Optional[int] = None) -> None:
        self.config = config or LSHADEConfig()
        self.rng = np.random.default_rng(seed)

    def _sample_cauchy_positive(self, loc: float, scale: float = 0.1) -> float:
        for _ in range(20):
            val = loc + scale * float(self.rng.standard_cauchy())
            if val > 0.0:
                return min(val, 1.0)
        return float(np.clip(loc, 0.1, 1.0))

    def optimize(
        self,
        init_population: List[np.ndarray],
        evaluate_fn: Callable[[np.ndarray], float],
        bounds: Tuple[np.ndarray, np.ndarray],
        local_search_fn: Optional[Callable[[np.ndarray], Tuple[np.ndarray, float]]] = None,
    ) -> Tuple[np.ndarray, float, List[float]]:
        """Run L-SHADE minimization over centroid arrays of shape (K, d).

        Args:
            init_population: List of initial centroid matrices, each shape (K, d).
            evaluate_fn: Maps centroids (K, d) -> scalar objective to minimize.
            bounds: (low, high) arrays broadcastable to (K, d).
            local_search_fn: Optional memetic refiner mapping centroids -> (refined_centroids, obj).

        Returns:
            (best_centroids, best_objective, history)
        """
        cfg = self.config
        low, high = bounds

        pop = [np.array(p, dtype=np.float64, copy=True) for p in init_population]
        fits = [float(evaluate_fn(p)) for p in pop]
        archive: List[np.ndarray] = []

        mem_f = np.full(cfg.memory_size, 0.5, dtype=np.float64)
        mem_cr = np.full(cfg.memory_size, 0.5, dtype=np.float64)
        mem_idx = 0

        best_idx = int(np.argmin(fits))
        best_pos = pop[best_idx].copy()
        best_fit = fits[best_idx]
        history: List[float] = [best_fit]
        stagnation = 0
        init_n = len(pop)

        for gen in range(1, cfg.max_generations + 1):
            n = len(pop)
            # Align all population members to current best regime ordering before DE mutation
            for i in range(n):
                _, pop[i], _ = align_regimes_hungarian(pop[i], best_pos)
            for i in range(len(archive)):
                _, archive[i], _ = align_regimes_hungarian(archive[i], best_pos)

            order = np.argsort(fits)
            p_num = max(2, int(round(cfg.p_best_rate * n)))
            p_best_pool = order[: min(p_num, n)]

            s_f: List[float] = []
            s_cr: List[float] = []
            s_df: List[float] = []

            new_pop: List[np.ndarray] = []
            new_fits: List[float] = []

            for i in range(n):
                r_mem = int(self.rng.integers(0, cfg.memory_size))
                f_i = self._sample_cauchy_positive(float(mem_f[r_mem]), 0.1)
                cr_i = float(np.clip(self.rng.normal(float(mem_cr[r_mem]), 0.1), 0.0, 1.0))

                pbest_idx = int(self.rng.choice(p_best_pool))
                x_pbest = pop[pbest_idx]

                # Pick r1 != i from pop
                r1_choices = [j for j in range(n) if j != i]
                r1 = int(self.rng.choice(r1_choices))
                x_r1 = pop[r1]

                # Pick r2 != i, r1 from pop U archive
                union_pool = [pop[j] for j in range(n) if j != i and j != r1] + archive
                x_r2 = union_pool[int(self.rng.integers(0, len(union_pool)))] if union_pool else x_r1

                # DE/current-to-pbest/1 mutation
                mutant = pop[i] + f_i * (x_pbest - pop[i]) + f_i * (x_r1 - x_r2)
                mutant = np.clip(mutant, low, high)

                # Binomial crossover
                cross_mask = self.rng.random(pop[i].shape) < cr_i
                j_rand_k = int(self.rng.integers(0, pop[i].shape[0]))
                j_rand_d = int(self.rng.integers(0, pop[i].shape[1]))
                cross_mask[j_rand_k, j_rand_d] = True
                trial = np.where(cross_mask, mutant, pop[i])

                trial_fit = float(evaluate_fn(trial))
                if trial_fit < fits[i]:
                    archive.append(pop[i].copy())
                    s_f.append(f_i)
                    s_cr.append(cr_i)
                    s_df.append(fits[i] - trial_fit)
                    new_pop.append(trial)
                    new_fits.append(trial_fit)
                else:
                    new_pop.append(pop[i])
                    new_fits.append(fits[i])

            pop, fits = new_pop, new_fits

            # Memetic local search on top elites periodically
            if local_search_fn is not None and gen % cfg.local_search_period == 0:
                elite_order = np.argsort(fits)[: min(cfg.local_search_elites, len(pop))]
                for e_idx in elite_order:
                    e = int(e_idx)
                    ref_c, ref_fit = local_search_fn(pop[e])
                    if ref_fit < fits[e]:
                        pop[e] = ref_c
                        fits[e] = ref_fit

            # Update success-history memory (weighted Lehmer mean)
            if s_f:
                df_arr = np.array(s_df, dtype=np.float64)
                w = df_arr / float(np.sum(df_arr))
                f_arr = np.array(s_f, dtype=np.float64)
                cr_arr = np.array(s_cr, dtype=np.float64)
                mem_f[mem_idx] = float(np.sum(w * (f_arr ** 2)) / max(float(np.sum(w * f_arr)), 1e-12))
                mem_cr[mem_idx] = float(np.sum(w * cr_arr))
                mem_idx = (mem_idx + 1) % cfg.memory_size

            # Track global best & stagnation
            cur_best_idx = int(np.argmin(fits))
            if fits[cur_best_idx] + 1e-7 < best_fit:
                best_fit = fits[cur_best_idx]
                best_pos = pop[cur_best_idx].copy()
                stagnation = 0
            else:
                stagnation += 1

            # Stagnation restart: re-diversify worst half around random bounds
            if stagnation >= cfg.stagnation_limit and len(pop) >= 4:
                order = np.argsort(fits)
                half = len(pop) // 2
                for idx in order[half:]:
                    j = int(idx)
                    pop[j] = self.rng.uniform(low, high)
                    fits[j] = float(evaluate_fn(pop[j]))
                stagnation = 0

            # Linear Population Size Reduction (LPSR)
            target_n = int(
                round(
                    ((cfg.min_pop_size - init_n) / max(cfg.max_generations, 1)) * gen + init_n
                )
            )
            target_n = max(cfg.min_pop_size, min(len(pop), target_n))
            if target_n < len(pop):
                keep = np.argsort(fits)[:target_n]
                pop = [pop[int(k)] for k in keep]
                fits = [fits[int(k)] for k in keep]

            # Trim archive size
            max_arch = max(2, int(round(cfg.archive_ratio * len(pop))))
            if len(archive) > max_arch:
                keep_arch = self.rng.choice(len(archive), size=max_arch, replace=False)
                archive = [archive[int(k)] for k in keep_arch]

            history.append(best_fit)

        # Final local polish on best solution
        if local_search_fn is not None:
            ref_c, ref_fit = local_search_fn(best_pos)
            if ref_fit < best_fit:
                best_pos, best_fit = ref_c, ref_fit
                history.append(best_fit)

        return best_pos, best_fit, history

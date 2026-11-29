"""Deterministic pytest suite verifying all four theorems of Track AF."""

from __future__ import annotations

import math
import numpy as np

from src.boolean_fourier_arrow import (
    popcount_array,
    theorem_2_1_influence_tower,
    theorem_3_1_noise_stability,
    theorem_4_1_bonami_anticonc,
    theorem_5_1_quantitative_arrow_fkn,
)


def make_majority(n: int) -> np.ndarray:
    """Majority on {-1, +1}^n (odd n): bit=0 -> +1, bit=1 -> -1."""
    pc = popcount_array(n)  # number of -1 coordinates
    return np.where(pc < n / 2.0, 1.0, -1.0)


def make_dictator(n: int, i: int = 0) -> np.ndarray:
    idx = np.arange(1 << n, dtype=np.int64)
    return np.where(((idx >> i) & 1) == 0, 1.0, -1.0)


def make_parity(n: int, mask: int) -> np.ndarray:
    idx = np.arange(1 << n, dtype=np.int64)
    res = np.ones(1 << n, dtype=np.float64)
    for b in range(n):
        if (mask >> b) & 1:
            res *= np.where(((idx >> b) & 1) == 0, 1.0, -1.0)
    return res


def make_tribes_2x2() -> np.ndarray:
    """4-variable OR of two 2-variable ANDs: (x0 & x1) OR (x2 & x3), returning +1 if True else -1."""
    idx = np.arange(16, dtype=np.int64)
    x0 = ((idx >> 0) & 1) == 0
    x1 = ((idx >> 1) & 1) == 0
    x2 = ((idx >> 2) & 1) == 0
    x3 = ((idx >> 3) & 1) == 0
    return np.where((x0 & x1) | (x2 & x3), 1.0, -1.0)


def make_and_k(n: int, k: int) -> np.ndarray:
    """Conjunction of first k variables: +1 iff x_0=...=x_{k-1}=+1, else -1."""
    idx = np.arange(1 << n, dtype=np.int64)
    mask = (1 << k) - 1
    return np.where((idx & mask) == 0, 1.0, -1.0)


def make_random_monotone_ltf(n: int, rng: np.random.Generator) -> np.ndarray:
    """Monotone linear threshold function sgn(w . x - theta) with w >= 0."""
    w = rng.uniform(0.1, 2.0, size=n)
    theta = float(rng.uniform(-0.8, 0.8))
    m = 1 << n
    idx = np.arange(m, dtype=np.int64)
    vals = np.zeros(m, dtype=np.float64)
    for b in range(n):
        vals += w[b] * np.where(((idx >> b) & 1) == 0, 1.0, -1.0)
    return np.where(vals >= theta, 1.0, -1.0)


def test_theorem_2_1_influence_tower_and_monotone_bound() -> None:
    rng = np.random.default_rng(20261129)

    # Structured monotone witnesses
    for f, n in [
        (make_dictator(1, 0), 1),
        (make_dictator(5, 2), 5),
        (make_majority(3), 3),
        (make_majority(5), 5),
        (make_majority(7), 7),
        (make_tribes_2x2(), 4),
        (make_and_k(5, 3), 5),
    ]:
        r = theorem_2_1_influence_tower(f, n)
        assert r["var_err"] < 1e-14
        assert r["inf_err"] < 1e-14
        assert r["max_deg1_inf_diff"] < 1e-14  # Monotone: I_i = f_hat({i})
        assert r["total_inf"] >= r["var_f"] - 1e-14
        assert r["bilaplacian"] * r["var_f"] >= r["total_inf"] ** 2 - 1e-13
        assert r["bd_lb"] - 1e-13 <= r["k_bar"] <= r["bd_ub"] + 1e-13
        assert r["d_max"] - r["d_min"] >= 2.0 * math.sqrt(r["sigma_k2"]) - 1e-13
        assert r["total_inf"] <= math.sqrt(n * r["W1"]) + 1e-14
        if n >= 2:
            assert r["total_inf"] < math.sqrt(n) - 1e-9

    # Random monotone LTFs and general real functions
    for n in (4, 5, 6):
        for _ in range(10):
            f_mon = make_random_monotone_ltf(n, rng)
            r = theorem_2_1_influence_tower(f_mon, n)
            assert r["inf_err"] < 1e-14
            if r["var_f"] > 1e-12:
                assert r["max_deg1_inf_diff"] < 1e-14
                assert r["bd_lb"] - 1e-12 <= r["k_bar"] <= r["bd_ub"] + 1e-12
                assert r["total_inf"] < math.sqrt(n)
            f_real = rng.normal(size=1 << n)
            r2 = theorem_2_1_influence_tower(f_real, n)
            assert r2["var_err"] < 1e-13
            assert r2["inf_err"] < 1e-13
            assert r2["bilaplacian"] * r2["var_f"] >= r2["total_inf"] ** 2 - 1e-12
            assert r2["bd_lb"] - 1e-12 <= r2["k_bar"] <= r2["bd_ub"] + 1e-12


def test_theorem_3_1_four_level_noise_sensitivity_chain() -> None:
    rng = np.random.default_rng(20261130)
    funcs = [
        (make_dictator(5, 0), 5),
        (make_majority(3), 3),
        (make_majority(5), 5),
        (make_tribes_2x2(), 4),
        (make_parity(5, 0b10110), 5),
        (make_and_k(5, 2), 5),
    ]
    for _ in range(24):
        n = int(rng.integers(4, 7))
        f = rng.choice([-1.0, 1.0], size=1 << n)
        if np.std(f) > 0:
            funcs.append((f, n))

    for f, n in funcs:
        for delta in (0.05, 0.15, 0.30, 0.45):
            r = theorem_3_1_noise_stability(f, n, delta)
            assert r["stab_lb"] - 1e-13 <= r["stab"] <= r["stab_ub"] + 1e-13
            assert r["l1"] - 1e-13 <= r["l2"] + 1e-13
            assert r["l2"] - 1e-13 <= r["ns"] + 1e-13
            assert r["ns"] - 1e-13 <= r["u1"] + 1e-13
            assert r["u1"] - 1e-13 <= r["u2"] + 1e-13


def test_theorem_4_1_bonami_and_schwartz_zippel() -> None:
    rng = np.random.default_rng(20261131)

    # Exact Schwartz-Zippel witness: d-conjunction prod_{i=0}^{d-1} (1 + x_i)/2 has P(f != 0) = 2^{-d}
    for d in (1, 2, 3, 4):
        n = 5
        idx = np.arange(1 << n, dtype=np.int64)
        mask = (1 << d) - 1
        conj = np.where((idx & mask) == 0, 1.0, 0.0)
        r = theorem_4_1_bonami_anticonc(conj, n, t=0.5)
        assert abs(r["deg"] - d) < 1e-12
        assert abs(r["p_nz"] - 2.0 ** (-d)) < 1e-15
        assert r["l4_trho"] <= r["l2_f"] + 1e-14
        assert r["l4_f"] <= r["kurtosis_ub"] + 1e-13
        assert r["p_tail"] >= r["pz_bonami_lb"] - 1e-14

    # 30 random low-degree polynomials (deg <= 3 on n=5,6)
    for _ in range(30):
        n = int(rng.integers(4, 7))
        d_target = int(rng.integers(1, 4))
        pc = popcount_array(n)
        f_hat = np.zeros(1 << n, dtype=np.float64)
        mask_d = pc <= d_target
        f_hat[mask_d] = rng.normal(size=int(np.sum(mask_d)))
        from src.boolean_fourier_arrow import fwht
        f = fwht(f_hat) * (1 << n)
        r = theorem_4_1_bonami_anticonc(f, n, t=0.5)
        assert r["l4_trho"] <= r["l2_f"] + 1e-13
        assert r["l4_f"] <= r["kurtosis_ub"] + 1e-12
        assert r["p_nz"] >= r["sz_lb"] - 1e-14
        assert r["p_tail"] >= r["pz_bonami_lb"] - 1e-14


def test_theorem_5_1_quantitative_arrow_and_fkn() -> None:
    rng = np.random.default_rng(20261201)

    # Exact witnesses verified by brute-force 6^n impartial-culture enumeration!
    # 1. Dictator: P(Cycle) = 0, eps_dict = 0
    r_dict = theorem_5_1_quantitative_arrow_fkn(make_dictator(4, 1), 4)
    assert abs(r_dict["p_cycle"]) < 1e-15
    assert r_dict["cycle_exact_err"] < 1e-15
    assert abs(r_dict["eps_dict"]) < 1e-15

    # 2. Constant: P(Cycle) = 1
    r_const = theorem_5_1_quantitative_arrow_fkn(np.ones(8), 3)
    assert abs(r_const["p_cycle"] - 1.0) < 1e-15
    assert r_const["cycle_exact_err"] < 1e-15

    # 3. Maj_3: P(Cycle) = 1/18 exactly, attaining left equality (2/9)(1 - W1)
    r_maj3 = theorem_5_1_quantitative_arrow_fkn(make_majority(3), 3)
    assert abs(r_maj3["p_cycle"] - 1.0 / 18.0) < 1e-15
    assert r_maj3["cycle_exact_err"] < 1e-15
    assert abs(r_maj3["p_cycle"] - r_maj3["cycle_lb"]) < 1e-15

    # 4. XOR_2: P(Cycle) = 1/3 exactly, attaining right equality (1/3)(1 - W1)
    r_xor2 = theorem_5_1_quantitative_arrow_fkn(make_parity(3, 0b011), 3)
    assert abs(r_xor2["p_cycle"] - 1.0 / 3.0) < 1e-15
    assert r_xor2["cycle_exact_err"] < 1e-15
    assert abs(r_xor2["p_cycle"] - r_xor2["cycle_ub"]) < 1e-15

    # 5. Perturbed dictator & 30 random Boolean rules on n in {3, 4, 5}
    base_dict = make_dictator(5, 0)
    for k_flip in (1, 2, 3, 4):
        f_p = base_dict.copy()
        f_p[:k_flip] *= -1.0
        r = theorem_5_1_quantitative_arrow_fkn(f_p, 5)
        assert r["cycle_exact_err"] < 1e-14
        assert r["p_l2_sq_err"] < 1e-14
        assert r["cycle_lb"] - 1e-14 <= r["p_cycle"] <= r["cycle_ub"] + 1e-14
        assert r["eps_dict"] <= r["fkn_ub"] + 1e-14
        assert r["eps_dict"] <= r["arrow_ub"] + 1e-14

    for _ in range(30):
        n = int(rng.integers(3, 6))
        f = rng.choice([-1.0, 1.0], size=1 << n)
        r = theorem_5_1_quantitative_arrow_fkn(f, n)
        assert r["cycle_exact_err"] < 1e-14
        assert r["p_l2_sq_err"] < 1e-14
        assert r["cycle_lb"] - 1e-14 <= r["p_cycle"] <= r["cycle_ub"] + 1e-14
        assert r["eps_dict"] <= r["fkn_ub"] + 1e-14
        assert r["eps_dict"] <= r["arrow_ub"] + 1e-14

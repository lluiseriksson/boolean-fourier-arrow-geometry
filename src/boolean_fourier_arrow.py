"""
Track AF: Exact Hypercube Spectral-Influence Towers, Four-Level Noise-Sensitivity
Sandwiches, Bonami-Schwartz-Zippel Anticoncentration, and Self-Contained
Quantitative Arrow-FKN Stability for Boolean Functions.

Author: Lluis Eriksson (Independent Researcher, Östersund, Sweden)
License: MIT
"""

from __future__ import annotations

import math
import numpy as np


def fwht(f: np.ndarray) -> np.ndarray:
    """Exact Fast Walsh-Hadamard Transform on {-1, +1}^n, returning Fourier coefficients f_hat(S).
    Index bit i (0 <= i < n) corresponds to coordinate x_i in {-1, +1} with bit=0 -> +1, bit=1 -> -1."""
    a = np.asarray(f, dtype=np.float64).copy()
    m = len(a)
    if m == 0 or (m & (m - 1)) != 0:
        raise ValueError("Length must be a power of 2")
    h = 1
    while h < m:
        for i in range(0, m, h * 2):
            u = a[i : i + h].copy()
            v = a[i + h : i + 2 * h].copy()
            a[i : i + h] = u + v
            a[i + h : i + 2 * h] = u - v
        h *= 2
    return a / m


def popcount_array(n: int) -> np.ndarray:
    m = 1 << n
    idx = np.arange(m, dtype=np.int64)
    pc = np.zeros(m, dtype=np.int64)
    for b in range(n):
        pc += (idx >> b) & 1
    return pc


def spectral_weights(f: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (f_hat, W_k for k=0..n)."""
    f_hat = fwht(f)
    pc = popcount_array(n)
    W = np.zeros(n + 1, dtype=np.float64)
    for k in range(n + 1):
        W[k] = float(np.sum(f_hat[pc == k] ** 2))
    return f_hat, W


def theorem_2_1_influence_tower(f: np.ndarray, n: int) -> dict[str, float]:
    """Verify exact influence identity, Bhatia-Davis degree-spread sandwich,
    bilaplacian Cauchy-Schwarz floor, and monotone Boolean sqrt(n) ceiling."""
    f_arr = np.asarray(f, dtype=np.float64)
    f_hat, W = spectral_weights(f_arr, n)
    mean_f = float(np.mean(f_arr))
    var_f = float(np.mean((f_arr - mean_f) ** 2))
    var_spec = float(np.sum(W[1:]))

    # Direct coordinate influences I_i[f] = E[(f(x) - f(x^{oplus i}))^2] / 4
    infs = np.zeros(n, dtype=np.float64)
    m = 1 << n
    idx = np.arange(m, dtype=np.int64)
    for i in range(n):
        flipped = idx ^ (1 << i)
        infs[i] = float(np.mean(((f_arr - f_arr[flipped]) * 0.5) ** 2))
    total_inf_direct = float(np.sum(infs))
    ks = np.arange(n + 1, dtype=np.float64)
    total_inf_spec = float(np.sum(ks * W))
    bilaplacian = float(np.sum((ks ** 2) * W))  # E[(Lf)^2]

    # Degree bounds
    nz = [k for k in range(1, n + 1) if W[k] > 1e-14]
    d_min = float(min(nz)) if nz else 0.0
    d_max = float(max(nz)) if nz else 0.0
    k_bar = total_inf_spec / var_spec if var_spec > 1e-14 else 0.0
    sigma_k2 = max(0.0, bilaplacian / var_spec - k_bar * k_bar) if var_spec > 1e-14 else 0.0

    bd_lb = d_min + sigma_k2 / (d_max - k_bar) if (d_max - k_bar) > 1e-12 else k_bar
    bd_ub = d_max - sigma_k2 / (k_bar - d_min) if (k_bar - d_min) > 1e-12 else k_bar

    # Degree-1 Fourier coefficients f_hat({i}) sit at indices 1 << i
    deg1_coeffs = np.array([f_hat[1 << i] for i in range(n)], dtype=np.float64)
    return {
        "var_err": abs(var_f - var_spec),
        "inf_err": abs(total_inf_direct - total_inf_spec),
        "var_f": var_f,
        "W1": float(W[1]),
        "total_inf": total_inf_spec,
        "bilaplacian": bilaplacian,
        "k_bar": k_bar,
        "sigma_k2": sigma_k2,
        "d_min": d_min,
        "d_max": d_max,
        "bd_lb": bd_lb,
        "bd_ub": bd_ub,
        "sum_deg1": float(np.sum(deg1_coeffs)),
        "max_deg1_inf_diff": float(np.max(np.abs(infs - deg1_coeffs))),
    }


def theorem_3_1_noise_stability(f: np.ndarray, n: int, delta: float) -> dict[str, float]:
    """Verify exact noise stability / sensitivity and the four-level noise-sensitivity chain
    for Boolean f in {-1, +1} and delta in (0, 1/2]."""
    f_arr = np.asarray(f, dtype=np.float64)
    _, W = spectral_weights(f_arr, n)
    rho = 1.0 - 2.0 * delta
    ks = np.arange(n + 1, dtype=np.float64)
    stab = float(np.sum((rho ** ks) * W))
    var_f = float(np.sum(W[1:]))
    w1 = float(W[1])
    inf_f = float(np.sum(ks * W))
    ns = 0.5 * (1.0 - stab)

    # Four-level chain for nonconstant Boolean f:
    # delta * Var <= delta * W1 + 2*delta*(1-delta)*(Var - W1) <= NS_delta <= (Var/2)*(1 - rho^{I/Var}) <= delta * I
    l1 = delta * var_f
    l2 = delta * w1 + 2.0 * delta * (1.0 - delta) * (var_f - w1)
    u1 = 0.5 * var_f * (1.0 - (rho ** (inf_f / var_f))) if var_f > 1e-14 else 0.0
    u2 = delta * inf_f

    # Exact stability sandwich: E[f]^2 + Var * rho^{I/Var} <= Stab_rho <= E[f]^2 + rho*W1 + rho^2*(Var - W1)
    stab_lb = float(W[0]) + (var_f * (rho ** (inf_f / var_f)) if var_f > 1e-14 else 0.0)
    stab_ub = float(W[0]) + rho * w1 + (rho ** 2) * (var_f - w1)

    return {
        "delta": delta,
        "rho": rho,
        "stab": stab,
        "stab_lb": stab_lb,
        "stab_ub": stab_ub,
        "ns": ns,
        "l1": l1,
        "l2": l2,
        "u1": u1,
        "u2": u2,
    }


def theorem_4_1_bonami_anticonc(f: np.ndarray, n: int, t: float = 0.5) -> dict[str, float]:
    """Verify Bonami (2,4) hypercontractivity ||T_{1/sqrt(3)} f||_4 <= ||f||_2,
    degree-d kurtosis ||f||_4 <= 3^{d/2} ||f||_2, exact hypercube Schwartz-Zippel
    P(f != 0) >= 2^{-d}, and Paley-Zygmund-Bonami tail anticoncentration."""
    f_arr = np.asarray(f, dtype=np.float64)
    f_hat, W = spectral_weights(f_arr, n)
    pc = popcount_array(n)
    nz = [k for k in range(n + 1) if W[k] > 1e-13]
    deg = max(nz) if nz else 0

    # Apply T_{1/sqrt(3)} via inverse FWHT (fwht is self-inverse up to 2^n scaling)
    rho_h = 1.0 / math.sqrt(3.0)
    trho_hat = f_hat * (rho_h ** pc)
    trho_f = fwht(trho_hat) * (1 << n)

    l2_f = float(np.sqrt(np.mean(f_arr ** 2)))
    l4_f = float((np.mean(f_arr ** 4)) ** 0.25)
    l4_trho = float((np.mean(trho_f ** 4)) ** 0.25)
    p_nz = float(np.mean(np.abs(f_arr) > 1e-12))
    p_tail = float(np.mean(np.abs(f_arr) > t * l2_f)) if l2_f > 0 else 0.0
    pz_bonami_lb = ((max(0.0, 1.0 - t * t)) ** 2) / (9.0 ** deg)

    return {
        "deg": float(deg),
        "l2_f": l2_f,
        "l4_f": l4_f,
        "l4_trho": l4_trho,
        "kurtosis_ub": (3.0 ** (0.5 * deg)) * l2_f,
        "p_nz": p_nz,
        "sz_lb": 2.0 ** (-deg),
        "p_tail": p_tail,
        "pz_bonami_lb": pz_bonami_lb,
    }


def theorem_5_1_quantitative_arrow_fkn(f: np.ndarray, n: int) -> dict[str, float]:
    """Verify Kalai's exact Arrow cycle identity, two-sided [2/9, 1/3] sandwich,
    exact fourth-moment degree-1 identity, and self-contained FKN / Arrow stability bounds."""
    f_arr = np.asarray(f, dtype=np.float64)
    f_hat, W = spectral_weights(f_arr, n)
    ks = np.arange(n + 1, dtype=np.float64)

    # Exact Kalai spectral formula: P(Cycle) = (1 + 3 * Stab_{-1/3}[f]) / 4
    stab_m13 = float(np.sum(((-1.0 / 3.0) ** ks) * W))
    p_cycle = 0.25 * (1.0 + 3.0 * stab_m13)

    # Exact brute-force enumeration of 6^n impartial-culture profiles when n <= 5
    p_cycle_exact = float("nan")
    if n <= 5:
        # 6 transitive voter profiles: (x_i, y_i, z_i) in {(+1,+1,-1), (+1,-1,-1), (-1,+1,-1), (-1,+1,+1), (+1,-1,+1), (-1,-1,+1)}
        # Bit representation: +1 -> 0, -1 -> 1
        triples = [
            (0, 0, 1),
            (0, 1, 1),
            (1, 0, 1),
            (1, 0, 0),
            (0, 1, 0),
            (1, 1, 0),
        ]
        # Build all 6^n index triples iteratively
        ix = np.array([0], dtype=np.int64)
        iy = np.array([0], dtype=np.int64)
        iz = np.array([0], dtype=np.int64)
        for bit in range(n):
            nx, ny, nz = [], [], []
            for bx, by, bz in triples:
                nx.append(ix | (bx << bit))
                ny.append(iy | (by << bit))
                nz.append(iz | (bz << bit))
            ix = np.concatenate(nx)
            iy = np.concatenate(ny)
            iz = np.concatenate(nz)
        fx, fy, fz = f_arr[ix], f_arr[iy], f_arr[iz]
        p_cycle_exact = float(np.mean((fx == fy) & (fy == fz)))

    w0 = float(W[0])
    w1 = float(W[1])
    eta = 1.0 - w1
    cycle_lb = (2.0 / 9.0) * (1.0 - w1) + (7.0 / 9.0) * w0
    cycle_ub = (1.0 / 3.0) * (1.0 - w1) + (2.0 / 3.0) * w0

    # Distance to nearest dictator / anti-dictator: min_{i, s} P(f(x) != s x_i) = (1 - max_i |f_hat({i})|) / 2
    deg1 = np.array([f_hat[1 << i] for i in range(n)], dtype=np.float64)
    max_abs_deg1 = float(np.max(np.abs(deg1)))
    eps_dict = 0.5 * (1.0 - max_abs_deg1)

    # Exact fourth-moment identity E[(g^2 - 1)^2] = (1 - W1)^2 + 2*(W1^2 - sum f_hat_i^4)
    g_hat = np.zeros_like(f_hat)
    for i in range(n):
        g_hat[1 << i] = f_hat[1 << i]
    g_vals = fwht(g_hat) * (1 << n)
    p_l2_sq_direct = float(np.mean((g_vals ** 2 - 1.0) ** 2))
    p_l2_sq_formula = (1.0 - w1) ** 2 + 2.0 * (w1 * w1 - float(np.sum(deg1 ** 4)))

    return {
        "p_cycle": p_cycle,
        "p_cycle_exact": p_cycle_exact,
        "cycle_exact_err": abs(p_cycle - p_cycle_exact) if not math.isnan(p_cycle_exact) else 0.0,
        "cycle_lb": cycle_lb,
        "cycle_ub": cycle_ub,
        "W0": w0,
        "W1": w1,
        "eta": eta,
        "eps_dict": eps_dict,
        "fkn_ub": min(0.5, 163.0 * eta),
        "arrow_ub": min(0.5, 732.0 * p_cycle),
        "p_l2_sq_err": abs(p_l2_sq_direct - p_l2_sq_formula),
    }

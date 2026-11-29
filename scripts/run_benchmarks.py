#!/usr/bin/env python3
"""Generate publication-quality figures and benchmark_summary.json for Track AF."""

from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.boolean_fourier_arrow import (
    fwht,
    popcount_array,
    theorem_2_1_influence_tower,
    theorem_3_1_noise_stability,
    theorem_4_1_bonami_anticonc,
    theorem_5_1_quantitative_arrow_fkn,
)
from tests.test_boolean_fourier import (
    make_and_k,
    make_dictator,
    make_majority,
    make_parity,
    make_random_monotone_ltf,
    make_tribes_2x2,
)


def main() -> None:
    fig_dir = ROOT / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261129)

    # ---- Benchmark Suite Summary (200 checks) ----
    t2_max_err = 0.0
    t2_n = 50
    for idx in range(t2_n):
        n = 4 + (idx % 3)
        f = make_random_monotone_ltf(n, rng) if idx < 25 else rng.normal(size=1 << n)
        r = theorem_2_1_influence_tower(f, n)
        t2_max_err = max(t2_max_err, r["var_err"], r["inf_err"])

    t3_n = 50
    t3_min_u1_ratio = math.inf
    for idx in range(t3_n):
        n = 5 if idx == 0 else 4 + (idx % 3)
        f = make_majority(5) if idx == 0 else rng.choice([-1.0, 1.0], size=1 << n)
        if np.std(f) == 0:
            f[0] *= -1.0
        r = theorem_3_1_noise_stability(f, n, 0.2)
        if r["u2"] > 0:
            t3_min_u1_ratio = min(t3_min_u1_ratio, r["u1"] / r["u2"])

    t4_n = 50
    t4_max_bonami_ratio = 0.0
    for idx in range(t4_n):
        n = 5
        d_target = 1 + (idx % 3)
        pc = popcount_array(n)
        f_hat = np.zeros(1 << n)
        f_hat[pc <= d_target] = rng.normal(size=int(np.sum(pc <= d_target)))
        f = fwht(f_hat) * (1 << n)
        r = theorem_4_1_bonami_anticonc(f, n, t=0.5)
        t4_max_bonami_ratio = max(t4_max_bonami_ratio, r["l4_trho"] / r["l2_f"])

    t5_n = 50
    t5_max_cycle_err = 0.0
    t5_max_l2_err = 0.0
    for idx in range(t5_n):
        n = 3 + (idx % 3)  # n in {3, 4, 5}, exact 6^n enumeration up to 7776 profiles
        f = rng.choice([-1.0, 1.0], size=1 << n)
        r = theorem_5_1_quantitative_arrow_fkn(f, n)
        t5_max_cycle_err = max(t5_max_cycle_err, r["cycle_exact_err"])
        t5_max_l2_err = max(t5_max_l2_err, r["p_l2_sq_err"])

    summary = {
        "t2_checks": t2_n,
        "t2_max_err": t2_max_err,
        "t3_checks": t3_n,
        "t3_min_jensen_gain_ratio": t3_min_u1_ratio,
        "t4_checks": t4_n,
        "t4_max_bonami_ratio": t4_max_bonami_ratio,
        "t5_checks": t5_n,
        "t5_max_cycle_err": t5_max_cycle_err,
        "t5_max_l2_err": t5_max_l2_err,
        "total_checks": t2_n + t3_n + t4_n + t5_n,
    }
    (ROOT / "paper" / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # ---- Figure 1: Four-Level Noise-Sensitivity Chain (Maj_5) & Monotone Influence Scaling ----
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 10})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300)

    deltas = np.linspace(0.01, 0.50, 100)
    f_maj5 = make_majority(5)
    l1s, l2s, nss, u1s, u2s = [], [], [], [], []
    for d in deltas:
        r = theorem_3_1_noise_stability(f_maj5, 5, float(d))
        l1s.append(r["l1"])
        l2s.append(r["l2"])
        nss.append(r["ns"])
        u1s.append(r["u1"])
        u2s.append(r["u2"])
    ax1.plot(deltas, u2s, color="#d62728", lw=1.6, ls=":", label=r"Linear ceiling $\delta\,\mathbf{I}[f]$")
    ax1.plot(deltas, u1s, color="#ff7f0e", lw=2.0, ls="--", label=r"Thm. 3.1(b) Jensen ceiling")
    ax1.plot(deltas, nss, color="#111111", lw=2.4, label=r"Exact $\mathbf{NS}_\delta[\mathrm{Maj}_5]$")
    ax1.plot(deltas, l2s, color="#1f77b4", lw=2.0, ls="-.", label=r"Thm. 3.1(b) degree-2 floor")
    ax1.plot(deltas, l1s, color="#7f7f7f", lw=1.5, ls=":", label=r"Poincaré floor $\delta\,\mathrm{Var}(f)$")
    ax1.set_xlim(0.0, 0.50)
    ax1.set_ylim(0.0, 0.98)
    ax1.set_xlabel(r"Bit-flip noise rate $\delta \in [0, 1/2]$")
    ax1.set_ylabel(r"Noise sensitivity $\mathbf{NS}_\delta[f]$")
    ax1.set_title(r"(a) Four-level noise-sensitivity chain ($\mathrm{Maj}_5$)")
    ax1.grid(alpha=0.28)
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    ns_odd = np.array([1, 3, 5, 7, 9, 11])
    inf_maj = [theorem_2_1_influence_tower(make_majority(int(k)), int(k))["total_inf"] for k in ns_odd]
    sqrt_n = np.sqrt(ns_odd)
    sqrt_2pi = np.sqrt(2.0 / math.pi) * np.sqrt(ns_odd)
    inf_dict = np.ones_like(ns_odd, dtype=float)
    ax2.plot(ns_odd, sqrt_n, color="#d62728", lw=2.0, ls="--", label=r"Strict ceiling $\sqrt{n}$ ($n \geq 2$)")
    ax2.plot(ns_odd, sqrt_2pi, color="#2ca02c", lw=1.6, ls=":", label=r"Asymptotic $\sqrt{2/\pi}\,\sqrt{n}$")
    ax2.plot(ns_odd, inf_maj, color="#111111", lw=2.2, marker="o", ms=4.5, label=r"Exact $\mathbf{I}[\mathrm{Maj}_n]$")
    ax2.plot(ns_odd, inf_dict, color="#1f77b4", lw=1.8, ls="-.", label=r"Poincaré floor $\mathbf{I}[\mathrm{Dict}_n] = 1$")
    ax2.set_xlabel(r"Dimension $n$ (odd)")
    ax2.set_ylabel(r"Total influence $\mathbf{I}[f]$")
    ax2.set_title(r"(b) Monotone Boolean influence ceiling $\mathbf{I}[f] < \sqrt{n}$")
    ax2.grid(alpha=0.28)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_noise_influence_bounds.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: Quantitative Arrow-Kalai Sandwich & Bonami (2,4) Hypercontractivity ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300)

    # Panel (a): Balanced voting rules (W0 = 0): P(Cycle) vs 1 - W1(f) bracketed by [2/9, 1/3]
    eta_grid = np.linspace(0.0, 1.0, 100)
    ax1.plot(eta_grid, eta_grid / 3.0, color="#d62728", lw=2.0, ls="--", label=r"Upper ceiling $\frac{1}{3}(1 - W_1)$ (deg $\leq 2$)")
    ax1.plot(eta_grid, (2.0 / 9.0) * eta_grid, color="#1f77b4", lw=2.0, ls="-.", label=r"Lower floor $\frac{2}{9}(1 - W_1)$ (deg $\in \{0,1,3\}$)")
    ax1.fill_between(eta_grid, (2.0 / 9.0) * eta_grid, eta_grid / 3.0, color="#ddeeff", alpha=0.55)

    # Plot balanced random + structured rules
    pts_eta, pts_cyc = [], []
    for _ in range(120):
        n = 4
        # Force balanced f (sum = 0)
        f = np.array([1.0] * 8 + [-1.0] * 8)
        rng.shuffle(f)
        r = theorem_5_1_quantitative_arrow_fkn(f, n)
        pts_eta.append(1.0 - r["W1"])
        pts_cyc.append(r["p_cycle"])
    ax1.scatter(pts_eta, pts_cyc, s=14, alpha=0.55, color="#555555", label=r"Balanced rules ($n=4$, $120$ samples)")
    # Named witnesses
    witnesses = [
        ("Dict", make_dictator(3, 0), 3, "#2ca02c", "D"),
        (r"$\mathrm{Maj}_3$", make_majority(3), 3, "#000000", "s"),
        (r"$\mathrm{Maj}_5$", make_majority(5), 5, "#9467bd", "^"),
        (r"$\mathrm{XOR}_2$", make_parity(3, 0b011), 3, "#d62728", "P"),
    ]
    for lbl, wf, wn, col, mk in witnesses:
        r = theorem_5_1_quantitative_arrow_fkn(wf, wn)
        ax1.scatter([1.0 - r["W1"]], [r["p_cycle"]], s=55, color=col, marker=mk, zorder=5, label=lbl)
    ax1.set_xlim(-0.03, 1.04)
    ax1.set_ylim(-0.015, 0.36)
    ax1.set_xlabel(r"Non-linear spectral energy $\eta = 1 - W_1(f)$")
    ax1.set_ylabel(r"Condorcet cycle probability $\Pr(\mathrm{Cycle}(f))$")
    ax1.set_title(r"(a) Exact Arrow--Kalai $[2/9, 1/3]$ spectral sandwich")
    ax1.grid(alpha=0.28)
    ax1.legend(loc="upper left", fontsize=7.0, framealpha=0.92, ncol=1)

    # Panel (b): Bonami hypercontractivity ratio ||T_rho f||_4 / ||f||_2 across rho in [0, 1]
    rhos = np.linspace(0.0, 1.0, 80)
    pc5 = popcount_array(5)
    f_and3 = make_and_k(5, 3)
    f_conj3 = 0.5 * (1.0 + f_and3)  # {0,1}-valued 3-conjunction (high kurtosis!)
    f_tribes = make_tribes_2x2()
    pc4 = popcount_array(4)
    f_m5 = make_majority(5)

    def bonami_curve(f_vec: np.ndarray, n_dim: int, pc_arr: np.ndarray) -> list[float]:
        fh = fwht(f_vec)
        l2 = float(np.sqrt(np.mean(f_vec ** 2)))
        out = []
        for rv in rhos:
            tf = fwht(fh * (rv ** pc_arr)) * (1 << n_dim)
            out.append(float((np.mean(tf ** 4)) ** 0.25) / l2)
        return out

    ax2.plot(rhos, bonami_curve(f_conj3, 5, pc5), color="#d62728", lw=2.2, label=r"$3$-conjunction $\prod_{i=1}^3 \frac{1+x_i}{2}$")
    ax2.plot(rhos, bonami_curve(f_tribes, 4, pc4), color="#1f77b4", lw=2.0, label=r"$\mathrm{Tribes}_{2\times 2}$")
    ax2.plot(rhos, bonami_curve(f_m5, 5, pc5), color="#2ca02c", lw=2.0, ls="--", label=r"$\mathrm{Maj}_5$")
    ax2.axvline(1.0 / math.sqrt(3.0), color="#111111", lw=1.5, ls="-.", label=r"Bonami threshold $\rho = 1/\sqrt{3}$")
    ax2.axhline(1.0, color="#7f7f7f", lw=1.2, ls=":")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 2.2)
    ax2.set_xlabel(r"Noise parameter $\rho \in [0, 1]$")
    ax2.set_ylabel(r"Hypercontractive ratio $\|T_\rho f\|_4 / \|f\|_2$")
    ax2.set_title(r"(b) Bonami $(2,4)$ contraction below $\rho = 1/\sqrt{3}$")
    ax2.grid(alpha=0.28)
    ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_arrow_bonami_geometry.pdf", bbox_inches="tight")
    plt.close(fig)
    print("FIGURES_AF_OK", json.dumps(summary))


if __name__ == "__main__":
    main()

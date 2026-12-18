#!/usr/bin/env python3
"""
Generate publication figures for:
"Disproof of Clarisse's Pure-State Witness Conjecture and Sharp Quadratic
 Schmidt Balls Around the Identity"

All mathematical values are evaluated at 50-digit mpmath precision and converted
to IEEE floats solely at the matplotlib drawing boundary.
"""
from __future__ import annotations

import os
from pathlib import Path
import mpmath as mp

mp.mp.dps = 50

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "legend.fontsize": 8.6,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.8,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def asymptotic_ratio(k: int, m: int) -> mp.mpf:
    kk = mp.mpf(k)
    mm = mp.mpf(m)
    num = kk**2 + (kk - 1) * mp.sqrt(kk * (kk + 1) / mm)
    den = kk**2 + (kk - 1) * mp.sqrt(kk * (kk + 1))
    return num / den


def make_fig1(out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), constrained_layout=True)

    # Panel (a): Theorem 2 asymptotic ratio across m = d - k
    ms = list(range(2, 21))
    styles = [
        (2, "#1f4e79", "o", r"$k=2$"),
        (3, "#c0392b", "s", r"$k=3$"),
        (5, "#1e8449", "^", r"$k=5$"),
        (10, "#7d3c98", "D", r"$k=10$"),
    ]
    for k, color, marker, label in styles:
        ys = [float(asymptotic_ratio(k, m)) for m in ms]
        ax1.plot(ms, ys, color=color, marker=marker, markersize=4.5, label=label)

    ax1.axhline(1.0, color="#2c3e50", linestyle="--", linewidth=1.2,
                label=r"Clarisse Conj. II.2 baseline ($1.0$)")
    ax1.axhline(0.5, color="#7f8c8d", linestyle=":", linewidth=1.2,
                label=r"Asymptotic floor ($1/2$)")

    # Exact rational benchmark at k=2, m=2, eps=1/10, u=3/4
    beta_q2 = mp.mpf(14039) / mp.mpf(224)
    beta_c22_lb = (mp.mpf(101) / mp.mpf(10)) * (mp.mpf(4) + mp.sqrt(mp.mpf(6)))
    ratio_bench = float(beta_q2 / beta_c22_lb)
    ax1.scatter([2], [ratio_bench], color="#d35400", s=70, zorder=6, marker="*",
                label=r"Exact finite-$\epsilon$ cert. ($k=2, m=2$)")
    ax1.annotate(
        r"$\beta_{Q_2}(3/4)/\beta_{\mathrm{C22,LB}} \approx 0.962$",
        xy=(2.0, ratio_bench),
        xytext=(3.4, 0.905),
        fontsize=8.3,
        color="#a04000",
        arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.1),
    )

    ax1.set_title(r"(a) Block-Trace Witness vs. Clarisse Conjecture II.2")
    ax1.set_xlabel(r"Tail multiplicity $m = d - k$")
    ax1.set_ylabel(r"Witness threshold ratio $\beta_{Q_k} / \beta_{\mathrm{C22}}$")
    ax1.set_xlim(1.5, 20.5)
    ax1.set_ylim(0.46, 1.07)
    ax1.set_xticks([2, 5, 8, 11, 14, 17, 20])
    ax1.grid(True, alpha=0.25, linewidth=0.6)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.91), frameon=True,
               framealpha=0.95, fontsize=7.6, ncol=2, columnspacing=0.8)

    # Panel (b): Theorem 6.2 quadratic Schmidt balls vs linear baselines & Conj II.1
    ks = list(range(1, 11))
    b_c21 = [float(2 * (2 * k * k - 1)) for k in ks]
    b_quad = [float(k * k + 2 * k - 1) for k in ks]
    b_lin2k = [float(2 * k) for k in ks]
    b_lin = [float(k + 1) for k in ks]

    ax2.plot(ks, b_c21, color="#1f4e79", marker="s", markersize=4.8,
             label=r"Clarisse Conj. II.1 / Thm. 5.1: $2(2k^2 - 1)$")
    ax2.plot(ks, b_quad, color="#c0392b", marker="o", markersize=4.8,
             label=r"Universal quadratic ball (Thm. 6.2(b)): $k^2 + 2k - 1$")
    ax2.plot(ks, b_lin2k, color="#2c3e50", linestyle="-.", marker="v", markersize=4.4,
             label=r"Prior linear bound (Clarisse 2006 / [6]): $2k$")
    ax2.plot(ks, b_lin, color="#7f8c8d", linestyle="--", marker="^", markersize=4.4,
             label=r"Linear bound (Quantum 2026, Thm. 5): $k + 1$")

    ax2.fill_between(ks, b_lin2k, b_quad, color="#c0392b", alpha=0.10)

    # Exact d=3 (15) and d=4 (38/3) points at k=2
    ax2.scatter([2], [15.0], color="#1e8449", s=70, zorder=7, marker="D",
                label=r"Sharp $d=3$ ball ($k=2$, Thm. 6.2(c)): $\beta = 15$")
    ax2.scatter([2], [float(mp.mpf(38) / mp.mpf(3))], color="#8e44ad", s=80, zorder=7, marker="*",
                label=r"Constructive $d=4$ ball ($k=2$): $\beta = 38/3$")

    ax2.set_title(r"(b) Dimension-Independent Schmidt Ball Thresholds $\beta_k$")
    ax2.set_xlabel(r"Schmidt number $k$")
    ax2.set_ylabel(r"Admissible ball radius $\beta_k$ (log scale)")
    ax2.set_yscale("log")
    ax2.set_xlim(0.6, 10.4)
    ax2.set_ylim(1.5, 4800)
    ax2.set_xticks(ks)
    ax2.grid(True, which="both", alpha=0.22, linewidth=0.6)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.5)

    pdf_path = out_dir / "fig1_clarisse_summary.pdf"
    png_path = out_dir / "fig1_clarisse_summary.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)


def make_fig2(out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15), constrained_layout=True)

    # Panel (a): Continuous-vs-discrete secular relaxation ratio
    # E_cont(m) = (k*m^2 - m) / (m - k) divided by 2*k*(2*k^2 - 1)
    # Wait: the formula for m equal copies with m * t^2/(1+t^2) = k is
    # t^2 = k/(m-k), S_1 = m*t, S_2 = m*t^2,
    # E = k*S_1^2 - S_2 = k*m^2*t^2 - m*t^2 = m*(k*m - 1)*k/(m - k).
    # Divided by k: beta_cont(m) = m*(k*m - 1)/(m - k).
    # Target is 2*(2*k^2 - 1).
    deltas = [mp.mpf(-1.05) + mp.mpf(i) * mp.mpf(2.1) / mp.mpf(300) for i in range(301)]
    curves = [
        (2, "#1f4e79", r"$k=2$"),
        (3, "#c0392b", r"$k=3$"),
        (5, "#1e8449", r"$k=5$"),
    ]
    for k, color, label in curves:
        kk = mp.mpf(k)
        target = mp.mpf(2) * (2 * kk**2 - 1)
        xs = []
        ys = []
        for dlt in deltas:
            m_val = 2 * kk + dlt
            if m_val > kk + mp.mpf("0.15"):
                beta_m = m_val * (kk * m_val - 1) / (m_val - kk)
                xs.append(float(dlt))
                ys.append(float(beta_m / target))
        ax1.plot(xs, ys, color=color, label=label)

        # Mark integer points m = 2k - 1 and m = 2k
        for d_int in (-1, 0):
            m_int = 2 * kk + mp.mpf(d_int)
            b_int = m_int * (kk * m_int - 1) / (m_int - kk)
            ax1.scatter([d_int], [float(b_int / target)], color=color, s=42, zorder=6)

        # Mark continuous minimum at m* = k + sqrt(k^2 - 1)
        m_star = kk + mp.sqrt(kk**2 - 1)
        b_star = 2 * kk**2 - 1 + 2 * kk * mp.sqrt(kk**2 - 1)
        ax1.scatter([float(m_star - 2 * kk)], [float(b_star / target)],
                    color=color, marker="x", s=50, zorder=7)

    ax1.axhline(1.0, color="#2c3e50", linestyle="--", linewidth=1.2,
                label=r"Discrete threshold $2(2k^2 - 1)$")
    ax1.axvspan(-0.5, 0.0, color="#f39c12", alpha=0.12,
                label=r"Dip interval for $k=2$: $(-1/k, 0)$")

    ax1.set_title(r"(a) Continuous Relaxation Dip vs. Integer Dimensions")
    ax1.set_xlabel(r"Effective dimension shift $m_{\mathrm{eff}} - 2k$")
    ax1.set_ylabel(r"Normalized threshold $\beta_{\mathrm{cont}}(m_{\mathrm{eff}}) / [2(2k^2 - 1)]$")
    ax1.set_xlim(-1.1, 1.05)
    ax1.set_ylim(0.992, 1.085)
    ax1.grid(True, alpha=0.25, linewidth=0.6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 0.98), frameon=True, framealpha=0.95, fontsize=8.1)

    # Panel (b): Exact discrete-minus-continuous gap 1 / (2k^2 - 1 + 2k*sqrt(k^2 - 1))
    ks = list(range(1, 13))
    gaps = []
    asymp = []
    for k in ks:
        kk = mp.mpf(k)
        g = mp.mpf(1) / (2 * kk**2 - 1 + 2 * kk * mp.sqrt(kk**2 - 1))
        gaps.append(float(g))
        asymp.append(float(mp.mpf(1) / (4 * kk**2)))

    ax2.plot(ks, gaps, color="#1f4e79", marker="o", markersize=5.2,
             label=r"Exact gap $\Delta_k = [2k^2 - 1 + 2k\sqrt{k^2 - 1}]^{-1}$")
    ax2.plot(ks, asymp, color="#c0392b", linestyle="--", linewidth=1.5,
             label=r"Asymptotic law $1 / (4k^2)$")

    ax2.set_title(r"(b) Exact Discrete-Continuous Gap $\Delta_k$")
    ax2.set_xlabel(r"Schmidt number $k$")
    ax2.set_ylabel(r"Gap $\Delta_k = 2(2k^2 - 1) - \inf_{m>k}\beta_{\mathrm{cont}}(m)$ (log scale)")
    ax2.set_yscale("log")
    ax2.set_xlim(0.6, 12.4)
    ax2.set_xticks(ks)
    ax2.grid(True, which="both", alpha=0.22, linewidth=0.6)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    pdf_path = out_dir / "fig2_secular_gap.pdf"
    png_path = out_dir / "fig2_secular_gap.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()
    make_fig1(out_dir)
    make_fig2(out_dir)
    print(f"FIGURES_OK: {out_dir}")


if __name__ == "__main__":
    main()

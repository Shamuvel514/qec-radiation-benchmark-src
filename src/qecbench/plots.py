"""Figures. Every function writes both PNG (for the GUI / README) and PDF (for the paper)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import theory  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.7, "lines.linewidth": 1.2,
                     "savefig.bbox": "tight", "savefig.dpi": 200})


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png")
    fig.savefig(out_dir / f"{name}.pdf")
    plt.close(fig)


def sweep_figure(summary, out_dir, name="fig1_sweep_and_gain", repro=None):
    p_grid = np.linspace(0, 0.25, 300)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax[0].errorbar(summary.p, summary.uncoded_mean, yerr=summary.uncoded_sd, fmt="o", ms=3,
                   color="0.35", capsize=2, label="Uncoded (simulated)")
    ax[0].errorbar(summary.p, summary.coded_mean,
                   yerr=[summary.coded_mean - summary.coded_wilson_lo,
                         summary.coded_wilson_hi - summary.coded_mean],
                   fmt="s", ms=3, color="C0", capsize=2, label="Repetition code (95% Wilson)")
    ax[0].plot(p_grid, theory.uncoded(p_grid), "--", color="0.5", lw=0.9, label=r"$P_L=p$")
    ax[0].plot(p_grid, theory.repetition(p_grid), "-", color="C3", lw=1.0,
               label=r"Eq. (1): $3p^2(1-p)+p^3$")
    ax[0].set(xlabel="Physical flip probability $p$", ylabel="Logical error rate $P_L$",
              title="(a) Linear scale")
    ax[0].legend(fontsize=6.2, frameon=False, loc="upper left")

    ax[1].loglog(summary.p, summary.gain, "o-", ms=3, color="C0", label="Original draw order")
    if repro is not None:
        ax[1].loglog(repro.p, repro.gain, "s--", ms=3, color="C2",
                     label="Independent re-implementation")
    ax[1].loglog(p_grid[1:], theory.gain(p_grid[1:]), "-", color="C3", lw=0.9,
                 label="Theory")
    ax[1].axhline(1, color="0.6", lw=0.7, ls=":")
    ax[1].set(xlabel="Physical flip probability $p$",
              ylabel=r"Gain $P_L^{\rm uncoded}/P_L^{\rm coded}$", title="(b) Coding gain")
    ax[1].legend(fontsize=6.5, frameon=False)
    _save(fig, out_dir, name)


def residual_figure(summary, out_dir, name="fig2_residuals", repro=None):
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.axhspan(-1, 1, color="0.92", zorder=0)
    ax.axhline(0, color="0.4", lw=0.7)
    ax.plot(summary.p, summary.z, "o-", ms=3, color="C0", label="Original draw order")
    if repro is not None:
        ax.plot(repro.p, repro.z, "s--", ms=3, color="C2", label="Re-implementation")
    ax.set_xscale("log")
    ax.set(xlabel="Physical flip probability $p$",
           ylabel=r"$z=(\bar P_L^{\rm coded}-P_L^{\rm Eq.1})/s_c$",
           title="Coded rate vs. Eq. (1), in batch SD")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    _save(fig, out_dir, name)


def burst_figure(burst_summary, out_dir, name="fig4_burst_sensitivity"):
    """burst_summary: long-format frame with columns p, q, gain (sim), theory_gain."""
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for p, g in burst_summary.groupby("p"):
        g = g.sort_values("q")
        qq = np.clip(g.q.to_numpy(), 1e-4, None)  # log axis cannot show q = 0
        line, = ax.loglog(qq, g.theory_gain, "-", lw=1.0, label=f"Theory, p={p:g}")
        ax.loglog(qq, g.gain, "o", ms=3, color=line.get_color())
    ax.axhline(1, color="0.6", lw=0.7, ls=":")
    ax.set(xlabel="Common-mode event probability $q$ (log)",
           ylabel="Coding gain (log)",
           title="Gain erosion under correlated flips\n(markers: simulation, lines: theory)")
    ax.legend(fontsize=6.5, frameon=False)
    _save(fig, out_dir, name)

"""Interactive demo: run the benchmark live and compare with theory.

    pip install -r requirements.txt
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from qecbench import theory  # noqa: E402
from qecbench.simulate import DEFAULT_P, DEFAULT_SEED, run_experiment  # noqa: E402

st.set_page_config(page_title="Bit-flip QEC benchmark", layout="wide")
st.title("Reproducible bit-flip QEC benchmark")
st.caption("Uncoded qubit vs. three-qubit repetition code under independent Pauli-X noise, "
           "with an optional correlated (common-mode) error sensitivity.")


@st.cache_data(show_spinner=False)
def cached_run(p_values, seed, n_batches, trials, mode, q):
    return run_experiment(p_values, seed=seed, n_batches=n_batches, trials=trials, mode=mode, q=q)


with st.sidebar:
    st.header("Experiment")
    p_choices = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.25]
    p_sel = tuple(st.multiselect("Physical error probabilities p", p_choices,
                                 default=list(DEFAULT_P)) or DEFAULT_P)
    trials = st.select_slider("Trials per batch", [250, 500, 1000, 2000, 5000], value=1000)
    n_batches = st.slider("Batches per p", 5, 100, 20)
    seed = int(st.number_input("Seed", value=DEFAULT_SEED, step=1))
    mode = st.radio("Draw order", ["separate", "matrix"],
                    help="separate = original paper; matrix = independent re-implementation")
    q = st.slider("Common-mode event probability q", 0.0, 0.5, 0.0, 0.005,
                  help="Probability per trial that all three qubits flip together. "
                       "0 reproduces the paper's model.")

raw, summary = cached_run(p_sel, seed, n_batches, trials, mode, q)

tab_bench, tab_burst, tab_theory, tab_data, tab_gap = st.tabs(
    ["Benchmark", "Correlated-error sensitivity", "Theory check", "Data", "Research gap & novelty"])

with tab_bench:
    c1, c2, c3 = st.columns(3)
    row = summary.loc[summary.p == 0.05] if (summary.p == 0.05).any() else summary.iloc[[0]]
    row = row.iloc[0]
    c1.metric("Uncoded P_L (p = %g)" % row.p, f"{row.uncoded_mean:.5f}",
              f"± {row.uncoded_sd:.5f} (batch SD)")
    c2.metric("Coded P_L (p = %g)" % row.p, f"{row.coded_mean:.5f}",
              f"± {row.coded_sd:.5f} (batch SD)", delta_color="off")
    c3.metric("Coding gain", f"{row.gain:.2f}", f"± {row.gain_sd:.2f}", delta_color="off")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    p_grid = np.linspace(0.001, 0.25, 300)
    ax[0].errorbar(summary.p, summary.uncoded_mean, yerr=summary.uncoded_sd, fmt="o",
                   color="0.35", capsize=3, label="Uncoded (simulated)")
    ax[0].errorbar(summary.p, summary.coded_mean,
                   yerr=[summary.coded_mean - summary.coded_wilson_lo,
                         summary.coded_wilson_hi - summary.coded_mean],
                   fmt="s", color="C0", capsize=3, label="Repetition code (95% Wilson)")
    ax[0].plot(p_grid, theory.repetition(p_grid, q), "-", color="C3", label="Theory (Eq. 1 + q)")
    ax[0].set(xlabel="p", ylabel="Logical error rate", title="Logical error vs. p")
    ax[0].legend(fontsize=8, frameon=False)
    ax[1].loglog(summary.p, summary.gain, "o-", color="C0", label="Simulated gain")
    ax[1].loglog(p_grid, theory.gain(p_grid, q), "-", color="C3", label="Theory")
    ax[1].axhline(1, color="0.6", ls=":")
    ax[1].set(xlabel="p", ylabel="Coding gain", title="Coding gain vs. p")
    ax[1].legend(fontsize=8, frameon=False)
    st.pyplot(fig)
    plt.close(fig)

with tab_burst:
    st.write("Effect of correlated, common-mode flips at the chosen q. The theoretical "
             "curves are exact for this model; the markers come from the simulation above.")
    st.latex(r"P_{\rm coded}=q+(1-q)\,[3p^2(1-p)+p^3],\qquad P_{\rm uncoded}=q+(1-q)\,p")
    qs = np.linspace(0, 0.5, 200)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for p_val in (0.01, 0.05, 0.10):
        ax.plot(qs, theory.gain(p_val, qs), label=f"p = {p_val:g}")
    ax.axvline(q, color="0.4", ls="--", lw=0.8, label=f"chosen q = {q:g}")
    ax.set(xlabel="Common-mode probability q", ylabel="Coding gain (theory)")
    ax.legend(fontsize=8, frameon=False)
    st.pyplot(fig)
    plt.close(fig)
    st.info("Common-mode flips do not reverse the benefit (advantage = (1 - q)(p - P_indep) > 0), "
            "but they compress the gain toward 1 as q grows.")

with tab_theory:
    st.write("Simulated versus exact coded rate, with the batch z-score "
             "(|z| < 1 means the simulation agrees with theory within one batch SD).")
    tbl = summary[["p", "coded_mean", "theory_coded", "abs_delta", "z", "theory_within_wilson"]]
    st.dataframe(tbl.style.format({"coded_mean": "{:.6f}", "theory_coded": "{:.6f}",
                                   "abs_delta": "{:.6f}", "z": "{:+.3f}"}),
                 use_container_width=True)

with tab_data:
    st.write("Batch-level counts (one row per batch) and per-p summary.")
    st.subheader("Summary")
    st.dataframe(summary, use_container_width=True)
    st.subheader("Batches")
    st.dataframe(raw, use_container_width=True)
    st.download_button("Download batches (CSV)", raw.to_csv(index=False).encode(),
                       "batches.csv", "text/csv")

with tab_gap:
    gap_file = ROOT / "docs" / "RESEARCH_GAP.md"
    st.markdown(gap_file.read_text() if gap_file.exists() else "_docs/RESEARCH_GAP.md missing_")

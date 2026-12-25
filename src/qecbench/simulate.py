"""Vectorised Monte Carlo for uncoded vs. three-qubit repetition-code logical error.

Two draw orders are provided so the original paper's result and an independent
re-implementation can both be regenerated:

* ``separate`` : three independent Bernoulli arrays, one per qubit (original paper).
* ``matrix``   : one (trials x 3) uniform array compared against p (re-implementation).

Given the same seed and draw order the output is bit-for-bit deterministic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats as st
from . import theory

DEFAULT_P = (0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.25)
DEFAULT_SEED = 20260703
DEFAULT_BATCHES = 20
DEFAULT_TRIALS = 1000
DRAW_MODES = ("separate", "matrix")


def sample_flips(rng: np.random.Generator, p: float, trials: int,
                 mode: str = "separate", q: float = 0.0) -> np.ndarray:
    """Return a (trials, 3) boolean array of physical flips for one batch."""
    if mode == "separate":
        flips = np.stack([rng.random(trials) < p for _ in range(3)], axis=1)
    elif mode == "matrix":
        flips = rng.random((trials, 3)) < p
    else:
        raise ValueError(f"unknown draw mode {mode!r}; expected one of {DRAW_MODES}")
    if q > 0.0:  # common-mode events flip all three qubits; no RNG is consumed when q == 0
        common = rng.random(trials) < q
        flips = flips | common[:, None]
    return flips


def sweep_raw(p_values=DEFAULT_P, *, seed: int = DEFAULT_SEED,
              n_batches: int = DEFAULT_BATCHES, trials: int = DEFAULT_TRIALS,
              mode: str = "separate", q: float = 0.0) -> pd.DataFrame:
    """Batch-level failure counts for every p. One RNG stream is shared across p."""
    rng = np.random.Generator(np.random.PCG64(seed))
    rows = []
    for p in p_values:
        for b in range(n_batches):
            flips = sample_flips(rng, p, trials, mode, q)
            rows.append(dict(
                p=float(p), batch=b, trials=trials,
                uncoded_fails=int(flips[:, 0].sum()),
                coded_fails=int((flips.sum(axis=1) >= 2).sum()),
            ))
    return pd.DataFrame(rows)


def summarize(raw: pd.DataFrame, q: float = 0.0) -> pd.DataFrame:
    """Per-p statistics from batch-level counts, with theory and tests attached."""
    out = []
    for p, g in raw.groupby("p", sort=True):
        n_trials = int(g.trials.iloc[0])
        u = g.uncoded_fails.to_numpy() / n_trials      # batch rates
        c = g.coded_fails.to_numpy() / n_trials
        um, us, ulo, uhi = st.mean_sd_ci(u)
        cm, cs, clo, chi = st.mean_sd_ci(c)
        pooled_n = n_trials * len(g)
        k_c = int(g.coded_fails.sum())
        k_u = int(g.uncoded_fails.sum())
        wlo, whi = st.wilson(k_c, pooled_n)
        plo, phi = st.clopper_pearson(k_c, pooled_n)
        th_u = float(theory.uncoded(p, q))
        th_c = float(theory.repetition(p, q))
        r, rsd = st.gain_sd(um, us, cm, cs)
        t_stat, w_p = st.welch_p(u, c)
        out.append(dict(
            p=p, q=q, n_batches=len(g), trials_per_batch=n_trials, pooled_trials=pooled_n,
            uncoded_mean=um, uncoded_sd=us, uncoded_ci_lo=ulo, uncoded_ci_hi=uhi,
            uncoded_pooled=k_u / pooled_n,
            coded_mean=cm, coded_sd=cs, coded_ci_lo=clo, coded_ci_hi=chi,
            coded_pooled=k_c / pooled_n, coded_wilson_lo=wlo, coded_wilson_hi=whi,
            coded_cp_lo=plo, coded_cp_hi=phi,
            theory_uncoded=th_u, theory_coded=th_c,
            abs_delta=abs(cm - th_c), z=(cm - th_c) / cs,
            theory_within_wilson=bool(wlo <= th_c <= whi),
            gain=r, gain_sd=rsd, theory_gain=th_u / th_c,
            welch_t=t_stat, welch_p=w_p,
        ))
    return pd.DataFrame(out)


def run_experiment(p_values=DEFAULT_P, *, seed=DEFAULT_SEED, n_batches=DEFAULT_BATCHES,
                   trials=DEFAULT_TRIALS, mode="separate", q=0.0):
    """Convenience wrapper returning (raw_batches, summary)."""
    raw = sweep_raw(p_values, seed=seed, n_batches=n_batches, trials=trials, mode=mode, q=q)
    return raw, summarize(raw, q=q)

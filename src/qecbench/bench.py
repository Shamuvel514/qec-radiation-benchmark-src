"""Performance measurements: throughput of the vectorised sampler vs. a naive
pure-Python loop, and wall-clock cost of the full default sweep."""
from __future__ import annotations

import platform
import random
import time

import numpy as np

from .simulate import DEFAULT_P, DEFAULT_SEED, sweep_raw


def naive_loop_fails(p: float, trials: int, seed: int) -> tuple[int, int]:
    """Reference implementation: one trial at a time in pure Python."""
    r = random.Random(seed)
    fu = fc = 0
    for _ in range(trials):
        f = [r.random() < p for _ in range(3)]
        fu += f[0]
        fc += sum(f) >= 2
    return fu, fc


def _timed(fn, repeat: int = 3):
    best = float("inf")
    result = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - t0)
    return best, result


def run_benchmarks(naive_trials: int = 200_000, vector_trials: int = 10_000_000) -> dict:
    info = dict(python=platform.python_version(), numpy=np.__version__,
                platform=platform.platform(), processor=platform.processor() or "unknown")

    # 1. Full default sweep, both draw orders (the cost users actually pay).
    sweep = {}
    for mode in ("separate", "matrix"):
        t, _ = _timed(lambda m=mode: sweep_raw(DEFAULT_P, seed=DEFAULT_SEED, mode=m))
        n = len(DEFAULT_P) * 20 * 1000
        sweep[mode] = dict(seconds=t, trials=n, trials_per_second=n / t)

    # 2. Vectorised sampler vs. naive loop at p = 0.05.
    t_naive, _ = _timed(lambda: naive_loop_fails(0.05, naive_trials, DEFAULT_SEED), repeat=2)
    rng = np.random.default_rng(DEFAULT_SEED)
    def vec():
        f = rng.random((vector_trials, 3)) < 0.05
        return f[:, 0].sum(), (f.sum(axis=1) >= 2).sum()
    t_vec, _ = _timed(vec, repeat=2)
    naive_tps = naive_trials / t_naive
    vec_tps = vector_trials / t_vec
    speedup = vec_tps / naive_tps

    return dict(
        environment=info,
        full_sweep=sweep,
        naive_loop=dict(trials=naive_trials, seconds=t_naive, trials_per_second=naive_tps),
        vectorised=dict(trials=vector_trials, seconds=t_vec, trials_per_second=vec_tps),
        speedup_vectorised_over_loop=speedup,
    )


def to_markdown(res: dict) -> str:
    e = res["environment"]
    s = res["full_sweep"]
    lines = [
        "# Performance",
        "",
        "Measured by `python -m qecbench.cli bench` on the machine below. Times are best-of-N",
        "wall-clock seconds. Your numbers will differ; rerun the command on your hardware.",
        "",
        f"- Python {e['python']}, NumPy {e['numpy']}",
        f"- Platform: {e['platform']}",
        f"- Processor: {e['processor']}",
        "",
        "## Full default sweep (8 values of p x 20 batches x 1000 trials = 160,000 trials)",
        "",
        "| Draw order | Seconds | Trials / s |",
        "|---|---:|---:|",
    ]
    for mode, v in s.items():
        lines.append(f"| {mode} | {v['seconds']:.4f} | {v['trials_per_second']:,.0f} |")
    nl, vv = res["naive_loop"], res["vectorised"]
    lines += [
        "",
        "## Sampler throughput at p = 0.05",
        "",
        "| Implementation | Trials | Seconds | Trials / s |",
        "|---|---:|---:|---:|",
        f"| Naive pure-Python loop | {nl['trials']:,} | {nl['seconds']:.4f} | {nl['trials_per_second']:,.0f} |",
        f"| Vectorised NumPy | {vv['trials']:,} | {vv['seconds']:.4f} | {vv['trials_per_second']:,.0f} |",
        "",
        f"Vectorised speed-up over the naive loop: **{res['speedup_vectorised_over_loop']:.0f}x**.",
        "",
    ]
    return "\n".join(lines)

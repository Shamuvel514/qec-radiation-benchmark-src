# qecbench: reproducible bit-flip QEC benchmark with correlated-error sensitivity

A seeded Monte Carlo study of a three-qubit repetition code against an uncoded qubit under independent Pauli-X noise, extended with a common-mode (correlated) error parameter. It includes exact predictions, statistical tests, performance measurements, a CLI, tests, and a Streamlit demo.

> **Scope.** This is a simulation of a deliberately simple error model. It does not model radiation physics, does not calibrate any dose-to-error mapping, and does not describe a hardware implementation.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                       # optional: makes `qecbench` importable everywhere

python -m qecbench.cli check           # self-test (should print PASSED)
python -m pytest -q                    # 13 tests
python -m qecbench.cli run             # regenerate results/, figures/, docs/RESULTS.md
python -m qecbench.cli bench           # regenerate docs/PERFORMANCE.md
streamlit run app/streamlit_app.py     # interactive demo
```

Tested with Python 3.13, NumPy 2.5, SciPy 1.18, pandas and Matplotlib current as of this release.

## Model

- Each physical qubit flips independently with probability `p` (Pauli-X).
- Optionally, a common-mode event with probability `q` per trial flips all three qubits together.
- Uncoded logical error: `P_L = q + (1 - q) p`.
- Repetition code (majority vote over 3): `P_L = q + (1 - q)(3p^2(1 - p) + p^3)`. With `q = 0` this is Eq. (1) of the paper.
- Coding gain: `G = P_uncoded / P_coded`.

## Repository layout

```
src/qecbench/
  theory.py      closed-form predictions and the Hadamard harness check
  simulate.py    vectorised sampler, sweeps, per-p statistics
  stats.py       t, Wilson, Clopper-Pearson intervals; Welch test; gain uncertainty
  plots.py       figures (PNG and PDF)
  bench.py       performance measurements
  cli.py         command-line entry point
app/streamlit_app.py   interactive GUI
tests/test_qecbench.py
results/         CSV summaries, batch-level raw data, summary.json, performance.json
figures/         generated figures
docs/            RESULTS.md, PERFORMANCE.md, RESEARCH_GAP.md
data/            (reserved for external data; empty by design, see below)
```

## Reproducibility

- Seed `20260703`, PCG64, 8 values of `p`, 20 batches of 1000 trials.
- `original` draw order: three independent Bernoulli arrays per batch (the paper's result).
- `matrix` draw order: one `(trials x 3)` uniform array per batch (independent re-implementation).
- The same seed and draw order give identical output on the same NumPy version. Across NumPy versions, the random stream is not guaranteed to be identical, so compare `results/batches_*.csv` before concluding that numbers differ.

## Statistical notes

- Batch means use Student-t intervals with 19 degrees of freedom. These check batch-to-batch stability, not the tightest interval for `p`.
- For small `p`, pooled Wilson and Clopper-Pearson intervals over all 20,000 trials are the more defensible choice, and the GUI and CLI report both.
- Welch's test compares batch means of the uncoded and coded rates at each `p`.
- The Welch p-value for the headline `p = 0.05` point is recomputed from the sweep's own batches in `results/summary_original.csv`. Earlier drafts of the paper reported a value from a different random stream; that value is superseded.

## Data

All raw batch counts are in `results/batches_original.csv` and `results/batches_reproduction.csv`. The summaries and burst-sensitivity grid are alongside them. No external radiation data is used.

## License

MIT. See `LICENSE`.

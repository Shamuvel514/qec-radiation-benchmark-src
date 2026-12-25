import numpy as np
import pytest

from qecbench import stats, theory
from qecbench.simulate import DEFAULT_P, sample_flips, sweep_raw, summarize, run_experiment


def test_hadamard_harness_matches_closed_form():
    assert np.allclose(theory.statevector_hadamard_probabilities(), [0.5, 0.0, 0.5, 0.0])


def test_eq1_at_p_005():
    assert theory.repetition(0.05) == pytest.approx(0.00725, abs=1e-12)


def test_eq1_limits():
    assert theory.repetition(0.0) == 0.0
    assert theory.repetition(1.0) == pytest.approx(1.0)
    assert theory.repetition(0.5) == pytest.approx(0.5)  # no benefit at p = 1/2


def test_common_mode_limits():
    # q = 1: every trial flips all qubits, so both codes always fail.
    assert theory.uncoded(0.05, 1.0) == pytest.approx(1.0)
    assert theory.repetition(0.05, 1.0) == pytest.approx(1.0)
    # q = 0 reduces to the independent model.
    assert theory.repetition(0.05, 0.0) == pytest.approx(theory.repetition(0.05))


def test_advantage_identity():
    # P_uncoded - P_coded = (1 - q) * (p - P_indep)
    p, q = 0.05, 0.1
    lhs = theory.advantage(p, q)
    rhs = (1 - q) * (p - theory.repetition_independent(p))
    assert lhs == pytest.approx(rhs)


def test_gain_is_at_least_one_for_small_p():
    for q in (0.0, 0.01, 0.1, 0.5):
        assert theory.gain(0.05, q) > 1.0


def test_wilson_contains_phat_and_stays_in_unit_interval():
    lo, hi = stats.wilson(7, 20000)
    assert 0 <= lo < 7 / 20000 < hi <= 1


def test_clopper_pearson_zero_count():
    lo, hi = stats.clopper_pearson(0, 1000)
    assert lo == 0.0 and 0 < hi < 0.01


def test_sampler_shapes_and_zero_noise():
    rng = np.random.default_rng(1)
    assert sample_flips(rng, 0.0, 50).sum() == 0
    assert sample_flips(rng, 0.1, 50).shape == (50, 3)


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        sample_flips(np.random.default_rng(1), 0.1, 10, mode="nope")


def test_sweep_is_deterministic():
    a = sweep_raw((0.05,), n_batches=5, trials=200)
    b = sweep_raw((0.05,), n_batches=5, trials=200)
    assert a.equals(b)


def test_simulation_agrees_with_theory_at_p005():
    _, s = run_experiment((0.05,), n_batches=20, trials=1000)
    row = s.iloc[0]
    # Within 4 batch-mean standard errors of the exact prediction.
    se = row.coded_sd / np.sqrt(row.n_batches)
    assert abs(row.coded_mean - row.theory_coded) < 4 * se
    assert row.theory_within_wilson


def test_full_default_sweep_matches_theory_everywhere():
    _, s = run_experiment(DEFAULT_P)
    assert s.theory_within_wilson.all()
    assert s.z.abs().max() < 1.0

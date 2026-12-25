"""Closed-form predictions for the bit-flip model.

Model
-----
Each physical qubit flips independently with probability ``p`` (Pauli-X).
Optionally, a *common-mode* event with probability ``q`` per trial flips all
three qubits at once. This is a deliberately simple stand-in for a correlated
radiation-induced burst; it is a sensitivity parameter, not a calibrated
radiation model.

Predictions
-----------
uncoded:            P_L = q + (1 - q) p
repetition (3 qb):  P_L = q + (1 - q) (3 p^2 (1 - p) + p^3)
gain:               G   = P_uncoded / P_coded
"""
from __future__ import annotations

import numpy as np


def uncoded(p, q: float = 0.0):
    """Logical error rate of a single physical qubit."""
    p = np.asarray(p, dtype=float)
    return q + (1.0 - q) * p


def repetition_independent(p):
    """Majority-vote failure probability with independent flips (Eq. 1 of the paper)."""
    p = np.asarray(p, dtype=float)
    return 3.0 * p**2 * (1.0 - p) + p**3


def repetition(p, q: float = 0.0):
    """Majority-vote failure probability including common-mode events."""
    return q + (1.0 - q) * repetition_independent(p)


def gain(p, q: float = 0.0):
    """Coding gain G = P_uncoded / P_coded."""
    return uncoded(p, q) / repetition(p, q)


def advantage(p, q: float = 0.0):
    """Absolute reduction in logical error rate, P_uncoded - P_coded.

    Algebraically this equals (1 - q) * (p - P_indep): common-mode events shrink
    the absolute benefit linearly in (1 - q) but never reverse its sign, so the
    code helps for every q < 1 whenever p < 1/2.
    """
    return uncoded(p, q) - repetition(p, q)


def statevector_hadamard_probabilities():
    """Closed-form harness check: H (x) I acting on |00> gives (1/2, 0, 1/2, 0)."""
    h = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    ket00 = np.array([1.0, 0.0, 0.0, 0.0])
    state = np.kron(h, np.eye(2)) @ ket00
    return np.abs(state) ** 2

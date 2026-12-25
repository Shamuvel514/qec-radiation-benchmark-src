# Research gap and novelty

## Problem

Space-borne superconducting quantum processors must tolerate radiation. Quantum error correction (QEC) is the usual defence, but the literature mixes three things that should be kept apart:

1. **the code's own benefit** under a stated error model,
2. **the device response** to radiation (quasiparticles, coherence loss, burst events), and
3. **the environment** (orbit, shielding, mission duration, dose or flux).

When these are mixed, a reader cannot tell how much of a reported improvement comes from the code and how much from an assumed radiation mapping. A simple code under a stated model is the right place to start, because its behaviour can be checked against exact mathematics.

## Gaps this project addresses

**Gap 1: no minimal, fully reproducible baseline for radiation-motivated QEC.**
Simulation results are often reported without seeds, raw batch data, or a closed-form check, so they cannot be regenerated or audited. The project provides a seeded pipeline with raw batch outputs, an exact prediction, and tests.

**Gap 2: little quantified sensitivity of the code benefit to correlated (common-mode) errors.**
Radiation events are a standard reason to expect correlated flips, but repetition-code analyses usually assume independence. The project adds a single, interpretable parameter, q, for the probability that all three qubits flip together, and gives the exact effect on the coding gain.

**Gap 3: no stated path from a benchmark to a calibrated, mission-specific claim.**
The project lists the stages required before a radiation-calibrated result is possible (environment specification, device response, error-type identification, calibrated mapping, circuit-level QEC, correlated-event modelling). None of these stages is performed here.

## Novelty (stated conservatively)

Please read this section with care. The mathematics is elementary, and I have not yet carried out a systematic literature search, so the novelty claims below are for the framing and the reproducible package, not for new theory.

| Contribution | What is new | What is not new |
|---|---|---|
| Exact model with common-mode events | Closed form: P_uncoded = q + (1 - q) p, P_coded = q + (1 - q)(3p^2(1 - p) + p^3). | The independent-flip formula is textbook. |
| Gain identity | Absolute advantage = (1 - q)(p - P_indep). Common-mode events shrink the benefit linearly and never reverse its sign for p < 1/2. | The identity is a direct algebraic consequence. |
| Sensitivity result | At p = 0.05 the gain falls from about 6.9 (q = 0) to about 1.35 (q = 0.1), and simulation agrees with theory across the grid. | The effect follows from the identity above. |
| Reproducible package | Seeded runs, both draw orders, batch-level data, Wilson and Clopper-Pearson intervals, Welch tests, tests, CLI, GUI. | Standard tooling. |

**Before claiming novelty in a manuscript**, run a literature search for "repetition code correlated errors gain", "common-mode QEC radiation", and "radiation-induced burst error QEC benchmark", and cite any closely related work.

## Reading the results

- Within this model, the code never makes things worse when p < 1/2. The question is how much it helps.
- The main threat is common-mode events. Once q is comparable to p^2, the gain at p = 0.05 has already dropped to about 5 (see `results/burst_sensitivity.csv`).
- Nothing here calibrates q, p, or any mapping from dose or flux to p. Those are the open items in the roadmap.

## Next steps

1. Literature review to confirm or refine the gap statement.
2. Replace the abstract q with a physically derived event rate (Stage 1 and 2 of the roadmap).
3. Extend the code to Z errors, then to a distance-3 surface code with syndrome extraction and a decoder.

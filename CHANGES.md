# What changed from the original simulator

## Bugs fixed

| # | Original problem | Fix |
|---|---|---|
| 1 | Privacy amplification existed but was never called, so no secret key was ever produced | Wired into the pipeline; reports the final key and secret-bits-per-pulse |
| 2 | Key-length formula `n − leak − 2log₂(1/ε)` ignored Eve's information from the error rate, so it would have produced insecure keys | Now `n(1−Δ)[1−h(e/(1−Δ))] − leak − log₂(2/ε_cor) − 2log₂(1/ε_sec)`, using a QBER upper bound |
| 3 | LDPC code hard-coded to (d_v=2, d_c=8); the QBER-driven rate was computed and then ignored; dead adaptive code | Rate chosen from QBER with a measured error-tolerance table, retries with stronger codes, manual override |
| 4 | Reconciliation failed at essentially every non-zero QBER | Redesigned decoder (vectorised normalised min-sum) + Cascade option; verified at 0–10% QBER |
| 5 | Failed blocks were silently dropped and their leaked bits not counted | Every published bit (failed attempts included) counts; failures reported per block |
| 6 | `bp_converged` meant "all blocks verified"; iterations were summed | Reported per block / attempt |
| 7 | Last block was zero-padded with *unknown* bits and decoded as if they might be in error | Balanced block sizes; any padding to a multiple of d_c uses bits known to both sides |
| 8 | Verification hash (SHA-256) not counted as leakage | Short universal-hash tag, counted in the leak |
| 9 | One seed was shared by Alice, Bob's basis, Bob's measurement noise and the sampler (correlated streams) | Independent streams from one master seed (regression-tested) |
| 10 | Debug prints inside the decoder and the channel, `QBER_THRESHOLD` hard-coded, stray comments, duplicate `gui.py`/`gui2.py`, duplicate `error_correction_v1/v2`, empty `ldpc_stream.py` | Removed; everything configurable and in one place |
| 11 | A saved config with `"seed": null` could not be re-loaded (found by the new tests) | Fixed |
| 12 | Measured QBER of 0 on a small sample made the code design assume a perfect channel | Error correction designed for ≥ 1/sample-size |

## New

Everything is a parameter (56 of them), step-by-step narrated log with three detail levels and a per-photon
trace, real qubit model, weak-coherent source, dark counts, free-space channel, Pauli/rotation/drift errors,
intercept-resend Eve with knowledge accounting, finite-size QBER bound, Cascade, theory-vs-simulation
comparison, presets, sweeps, run history, CLI, tests.

## Version 5: plugin architecture

* `Protocol` and `Reconciler` base classes + registries; BB84, B92, LDPC and Cascade are plugins.
* `reconcile.py` is now method-independent (blocks, verification, retries, leak accounting).
* Method / protocol parameters moved out of the core config into each plugin's `Options`
  (`reconciliation.cascade_passes` is now `ec.cascade.passes`, `reconciliation.max_iter` is `ec.ldpc.max_iter`, etc.).
* B92 added as the second protocol; `--plugin FILE.py`, `$QKD_PLUGINS`, `python -m qkd plugins`; EXTENDING.md.

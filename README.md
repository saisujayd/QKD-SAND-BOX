# QKD Sandbox: a tunable, narrated BB84 simulator

Every stage of BB84 quantum key distribution is simulated and **explained as it runs**, and **every
parameter can be changed** (in a GUI, on the command line, or from a JSON file) so you can poke the
system and see what happens.

```
Alice ─► state prep ─► [Eve] ─► channel ─► Bob's detector ─► sifting ─► QBER estimate
                                                   ─► error correction ─► privacy amplification ─► secret key
```

## Quick start

```bash
pip install -r requirements.txt
python run_gui.py                                   # the sandbox GUI
python -m qkd run --preset eve_intercept_resend     # one run, full narrated log in the terminal
python -m qkd run --set channel.distance_km=60 --set detector.dark_count_prob=1e-4 --log full
python -m qkd sweep --param channel.distance_km --values 0:150:10 \
        --metric qber --metric key_rate_per_pulse --plot sweep.png
python -m qkd params                                # every parameter, range and explanation
python -m qkd plugins                               # list protocols and error-correction methods
python -m qkd --plugin examples/plugins/one_pass_parity.py run --set reconciliation.method=one_pass_parity
python -m pytest                                    # 63 tests
```

## The GUI

* **Left:** one tab per component (Source, Channel, Eve, Detector, QBER, Error correction, Privacy, Log).
  Controls are generated from the parameter definitions: click one to read what it does, its unit and its
  allowed range; invalid input turns red. Tick *Re-run automatically* for true sandbox mode.
* **Step-by-step log:** streams in live while the simulation runs. Each step shows what is happening and why,
  the parameters used, the formulas, the numbers produced, previews of the actual bit strings, and tables.
  Switch between *summary / detailed / full* without re-running. *Full* adds a per-photon trace
  (Alice's state → Eve → photons reaching Bob → Bob's basis → click → bit) and per-block error-correction records.
* **Results and keys:** summary numbers and the final secret keys of Alice and Bob.
* **Run history:** every run is recorded; double-click a row to restore its parameters and compare experiments.
* **Parameter sweep:** vary any numeric parameter, average over repeats, plot, export CSV.
* Presets (top bar), save/load configs as JSON, export the log as text / HTML / JSON.

## What is simulated

| Stage | Model | Tunable (examples) |
|---|---|---|
| Alice | random bits and bases, biased if you like | pulses, P(Z basis), P(bit=1) |
| Source | ideal single photons **or** weak laser pulses (Poisson photon number) | mean photon number μ |
| State | real qubit vectors; Born-rule measurement, rotations, Pauli gates | – |
| Eve | intercept-resend with her own random basis, partial interception | interception probability, her basis bias |
| Channel | ideal / fibre (dB/km) / free-space (aperture, divergence, atmosphere); binary-symmetric errors, X/Z/depolarising errors, fixed polarisation misalignment, random drift | distance, attenuation, every error rate |
| Bob | random basis, detector efficiency, dark counts | P(Z), η, dark-count probability |
| Estimation | random sample, QBER, finite-size (Serfling-type) upper bound, abort rule | fraction/count, ε, abort QBER |
| Protocol | **BB84** or **B92**, selectable (`protocol`), add your own as a plugin | protocol options `proto.<name>.*` |
| Reconciliation | **LDPC** (Gallager regular codes, normalised min-sum BP, syndrome decoding, rate ladder with retries) **or Cascade**; per-block universal-hash verification | method, block size, f, margins, iterations, passes, tag length |
| Privacy amplification | FFT-based Toeplitz hashing; finite-key length formula incl. Eve's information, all leakage, ε terms, multi-photon penalty | ε_sec, ε_cor, extra margin |

All randomness comes from independent streams derived from one master seed (empty = fresh each run).
`expected` values from textbook formulas are printed beside the simulated ones, e.g. full intercept-resend
gives QBER ≈ 25%, a rotation θ gives sin²θ, click probability is `T·η` or `1−exp(−μTη)`.

## Extending: new protocols and new error-correction methods

Both are **plugins**: one small class + one decorator, no core files edited, and the new choice appears in the GUI,
CLI, JSON configs, sweeps and the step log automatically (including its own parameters). Any error-correction method
works with any protocol. See **[EXTENDING.md](EXTENDING.md)** for templates, and `examples/plugins/one_pass_parity.py`
for a complete external plugin loaded with `--plugin`.

## Things to try

* `eve_intercept_resend` preset → QBER ≈ 25%, protocol aborts. Then lower `eve.interception_prob` to 0.2:
  QBER ≈ 5%, the key survives but shrinks; the log shows exactly where the bits go.
* Sweep `channel.distance_km` with `detector.dark_count_prob=1e-4`: watch dark counts take over the QBER and the
  key die at long range.
* `weak_coherent` preset: raise μ from 0.1 to 0.5 and see the multi-photon penalty remove the key.
* Switch `reconciliation.method` between `ldpc` and `cascade` and compare *leaked bits* and efficiency f.
* Shrink `estimation.sample_fraction` and see how the finite-size margin widens and the key shrinks.
* `--set protocol=b92`: the two-state protocol keeps only ~25% of detections; compare its log with BB84's.
* `teaching_small` preset with `log.verbosity=full`: 400 pulses, small enough to follow by hand.

## Layout

```
qkd/registry.py            plugin registries + @register_protocol / @register_reconciler
qkd/plugins.py             load plugin files from outside the package (--plugin, $QKD_PLUGINS)
qkd/config.py              all parameters (type, range, unit, help) + presets: the single source of truth
qkd/quantum.py             qubit states, gates, measurement
qkd/optics.py              source, channel, Eve, detector
qkd/protocols/             base.py (contract), bb84.py, b92.py              <- add protocols here
qkd/reconciliation/        base.py (contract), reconcile.py (generic driver: blocks, verification, leak count),
                           methods/ldpc_method.py, methods/cascade_method.py <- add methods here
                           ldpc.py, cascade.py   (the algorithms the built-in methods use)
qkd/theory.py              closed-form expectations (protocol-specific part comes from the plugin)
qkd/privacy.py             Toeplitz hashing, key-length formula
qkd/pipeline.py            the protocol-independent run and its narration
qkd/steplog.py, sweep.py, cli.py, gui/app.py
tests/                     63 tests (incl. test_plugins.py),  examples/  sample logs, config, example plugin
```

Adding a parameter = add one line in `config.py` (or one `P(...)` field in a plugin's `Options`); the GUI control, CLI `--set`, validation, JSON and sweeps pick it up.

## Honest limitations

* The key-length formula is a *simplified* finite-key bound (GLLP-style multi-photon term, Serfling QBER margin),
  not a full composable security proof. Good for understanding and trends, not for certifying a real system.
* B92's security analysis is not implemented: it reuses the BB84 phase-error relation as a labelled placeholder.
* Eve is intercept-resend only. No photon-number-splitting attack, no decoy-state protocol (so a laser source
  needs a small μ), no Trojan-horse or detector-blinding attacks.
* Regular LDPC codes are far from capacity at high rate (f ≈ 1.5–2.5 at low QBER); Cascade reaches f ≈ 1.1–1.2.
  Production systems use optimised irregular/rate-compatible LDPC codes.
* Multi-photon pulses share one polarisation state, double clicks are not modelled, timing is not modelled.
* `channel.bit_error_prob` is a convenient binary-symmetric shortcut (QBER = p); the Pauli/rotation/depolarising
  options are the physically-motivated alternatives.

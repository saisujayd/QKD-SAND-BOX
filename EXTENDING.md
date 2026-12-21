# Adding your own protocol or error-correction method

The simulator has **two extension points**. Each is one small class that you register with a decorator.
You never edit `pipeline.py`, `config.py`, the CLI or the GUI: a registered plugin automatically appears in
the config choices, the GUI drop-downs, `--set`, sweeps, JSON configs, the step log and `python -m qkd plugins`.

| You want to add | Subclass | Decorator | Select it with | Reference implementations |
|---|---|---|---|---|
| a **protocol** (BB84, B92, SARG04, ...) | `qkd.protocols.base.Protocol` | `@register_protocol` | `--set protocol=NAME` | `qkd/protocols/bb84.py`, `b92.py` |
| an **error-correction method** | `qkd.reconciliation.base.Reconciler` | `@register_reconciler` | `--set reconciliation.method=NAME` | `qkd/reconciliation/methods/ldpc_method.py`, `cascade_method.py` |

Two ways to ship a plugin:

1. **Drop a file in the package**: put it in `qkd/protocols/` or `qkd/reconciliation/methods/` and add one import line
   to that folder's `__init__.py`.
2. **Keep it outside** (no core edits at all): write `my_plugin.py` anywhere and run
   `python -m qkd --plugin my_plugin.py run --set ...`, or `QKD_PLUGINS=my_plugin.py python run_gui.py`,
   or `qkd.load_plugin_file("my_plugin.py")` in Python. A complete example is
   `examples/plugins/one_pass_parity.py`.

Error correction and protocols are independent: **every error-correction method works with every protocol**, because
the correction stage only sees two bit strings (Alice's and Bob's sifted key) and the estimated QBER.

---

## 1. A new error-correction method

Implement one method, `attempt()`: make Bob's block equal to Alice's, and say how many bits you published.

```python
from dataclasses import dataclass
from qkd.config import P
from qkd.reconciliation import Reconciler, AttemptResult
from qkd.registry import register_reconciler

@dataclass
class Options:                      # optional: becomes ec.my_method.* in GUI / CLI / JSON, with validation
    rounds: int = P(3, "How many rounds to run.", min=1, max=20)

@register_reconciler
class MyMethod(Reconciler):
    name = "my_method"              # lowercase; used as  reconciliation.method = my_method
    description = "One line shown in `python -m qkd plugins`."
    Options = Options               # omit if you have no parameters
    table_columns = ["rounds", "bits published"]       # extra columns of the per-block log table

    def prepare(self, ctx):                            # optional, once per run
        ctx.state["target_rate"] = ...                 # ctx.q_est, ctx.q_design, ctx.options, ctx.cfg

    def attempt(self, alice, bob, attempt_no, prev, ctx, rng, block_index):
        corrected = bob.copy()
        leaked = 0
        # ... talk to "Alice" over the public channel; every bit you reveal adds to `leaked` ...
        return AttemptResult(corrected, leaked, info={"rounds": ctx.options.rounds},
                             row=[ctx.options.rounds, leaked])      # row matches table_columns
```

What the framework does for you (so you cannot get it wrong):

* cuts the key into blocks of `reconciliation.block_size`;
* **verifies** every attempt with a universal-hash tag and retries (`max_attempts`, default `1 + max_retries`; `prev`
  holds earlier attempts so a retry can be stronger or continue from `prev[-1].corrected`);
* **counts leakage**: `leaked_bits` of every attempt, failed ones included, plus the tag, flows into the
  privacy-amplification key length. If your method under-reports `leaked_bits` the final key is no longer secure,
  so report honestly (a test shows a method that publishes the whole block ends with a 0-bit key);
* prints the per-block table, totals, and efficiency `f = leaked / (n·h(QBER))`.

Optional hooks `describe(ctx, step)` and `after(ctx, result, step)` receive the log `Step`, so your method can narrate
itself: `step.note("...")`, `step.formula("...")`, `step.metric("name", value)`, `step.table(title, cols, rows)`.

Rule of thumb for `attempt`: use `alice` only to compute what would genuinely be published (a syndrome, a parity); never
let your algorithm read Alice's bits to decide where the errors are.

---

## 2. A new protocol

A protocol answers four questions: what does Alice draw, how is it encoded in a qubit, what does Bob measure, and
which events are kept and what bit does Bob infer. Everything else (source, Eve, channel, detectors, QBER,
reconciliation, privacy amplification) is shared.

```python
import numpy as np
from qkd import quantum as q
from qkd.protocols.base import Protocol, SiftResult
from qkd.registry import register_protocol

@register_protocol
class MyProtocol(Protocol):
    name = "my_protocol"
    description = "One line."
    # Options = MyOptions            # optional dataclass of P(...) parameters -> proto.my_protocol.*

    # texts shown in the step log (what makes the simulation educational)
    alice_title = "..."; alice_what = "..."; encode_what = "..."
    bob_what = "..."; sift_title = "..."; sift_what = "..."; sift_formula = "..."

    def alice(self, cfg, opts, rng):
        bits = (rng.random(cfg.source.num_pulses) < cfg.source.p_one).astype(np.uint8)
        setting = ...                                  # per-pulse encoding choice (any small ints)
        return bits, setting

    def encode(self, cfg, opts, bits, setting):
        psi = q.prepare(bits, setting)                 # (N,2) complex states: bit/basis -> |0>,|1>,|+>,|->
        return psi, setting.copy()                     # 2nd value: prepared basis 0=Z / 1=X per pulse

    # default: Bob picks Z/X with probability detector.p_z_bob. Override bob_setting() to change it.

    def sift(self, cfg, opts, bits, setting, bsetting, bob_raw, click):
        idx = np.nonzero(click & (...))[0]             # which pulses are kept
        return SiftResult(idx, bits[idx], <bob's inferred bits>[idx])

    def state_labels(self, bits, setting, k):          # for the trace / state preview
        return [q.label(b, s) for b, s in zip(bits[:k], setting[:k])]
```

Optional hooks, all documented in `qkd/protocols/base.py`:

| Hook | Purpose |
|---|---|
| `theory(cfg, opts, base)` | closed-form expected sifting probability and QBER (shown next to the simulated values) |
| `phase_error_bound(cfg, opts, e_bit)` | how the protocol's security proof turns the bit error into the phase error used by privacy amplification. **Put your protocol's proof here**; the default is the BB84 relation |
| `eve_knowledge(...)` | simulation-only accounting of what Eve learned |
| `describe_alice(step, ...)`, `setting_letters`, `p_sift_label` | log wording |

`b92.py` is the shortest complete example: two states, a different sifting rule, a theory hook and an honest
`phase_error_bound` warning that its security analysis is a placeholder.

Limits of the current qubit model: states are single polarisation qubits measured in Z or X. A protocol that needs
more bases (six-state) or entanglement (E91/BBM92) needs a small extension of `qkd/quantum.py` and `optics.py`; the
reconciliation, estimation and privacy-amplification stages need no change.

---

## 3. Testing a plugin

Copy the pattern in `tests/test_plugins.py`: register a class inside a test, run a small simulation, assert on
`result.summary` (`qber`, `sifted`, `leak_bits`, `final_key_length`, `keys_match`). Good invariants for a new method:
the verified output keys are equal; `leak_bits` is at least the Shannon limit `n·h(QBER)`; failures are reported, not
hidden. For a new protocol: zero noise gives zero QBER and equal keys; noise and Eve raise the QBER as your theory
predicts.

"""Extensibility: new protocols and error-correction methods can be added without touching core files."""
import dataclasses, json, os
import numpy as np
import pytest

import qkd
from qkd import SimConfig, registry, run, register_protocol, register_reconciler
from qkd.config import P
from qkd.cli import main
from qkd.protocols.bb84 import BB84
from qkd.reconciliation import AttemptResult, Reconciler
from qkd.theory import expected

HERE = os.path.dirname(__file__)
EXAMPLE = os.path.join(HERE, "..", "examples", "plugins", "one_pass_parity.py")


@pytest.fixture
def cleanup():
    before_p, before_r = set(registry.protocols.names()), set(registry.reconcilers.names())
    yield
    for n in set(registry.protocols.names()) - before_p:
        registry.protocols._items.pop(n)
    for n in set(registry.reconcilers.names()) - before_r:
        registry.reconcilers._items.pop(n)


def cfg(**kw):
    c = SimConfig(); c.set("seed", 4); c.set("source.num_pulses", 40_000); c.set("channel.channel_type", "ideal")
    for k, v in kw.items():
        c.set(k.replace("__", "."), v)
    return c


def test_builtin_plugins_registered():
    assert {"bb84", "b92"} <= set(registry.protocols.names())
    assert {"ldpc", "cascade"} <= set(registry.reconcilers.names())


def test_b92_works_end_to_end_with_25_percent_sifting():
    c = cfg(protocol="b92")
    r = run(c)
    s = r.summary
    assert abs(s["sifted"] / 40_000 - 0.25) < 0.01
    assert abs(s["sifted"] - expected(c)["expected_sifted"]) < 5 * np.sqrt(s["sifted"])
    assert s["qber"] == 0 and s["keys_match"] is True and s["final_key_length"] > 0
    assert any("PLACEHOLDER" in w for st in r.log.steps for w in st.warnings)   # honest security caveat


def test_b92_noise_and_eve_create_errors():
    assert run(cfg(protocol="b92", channel__bit_error_prob=0.05)).summary["true_remaining_error_rate"] > 0.02
    assert run(cfg(protocol="b92", eve__attack="intercept_resend")).summary["qber"] > 0.05


def test_runtime_protocol_with_own_options(cleanup):
    @dataclasses.dataclass
    class Opts:
        keep_every: int = P(2, "Keep only every k-th matching event.", min=1, max=100)

    @register_protocol
    class Thinned(BB84):
        name = "thinned"
        description = "BB84 that only keeps every k-th matching event"
        Options = Opts

        def sift(self, cfg, opts, bits, setting, bsetting, bob_raw, click):
            res = super().sift(cfg, opts, bits, setting, bsetting, bob_raw, click)
            keep = np.arange(len(res.idx)) % opts.keep_every == 0
            res.idx, res.alice_key, res.bob_key = res.idx[keep], res.alice_key[keep], res.bob_key[keep]
            return res

    c = cfg(protocol="thinned")                 # appears in choices, and its option exists on an old SimConfig
    c.set("proto.thinned.keep_every", 4)
    full = run(cfg(protocol="bb84")).summary["sifted"]
    assert abs(run(c).summary["sifted"] - full / 4) < 0.03 * full
    # options survive JSON round trip and are listed for GUI/CLI
    back = SimConfig.from_dict(json.loads(c.to_json()))
    assert back.get("proto.thinned.keep_every") == 4
    assert "proto.thinned.keep_every" in [p for p, _, _ in c.iter_params()]
    with pytest.raises(ValueError):
        c.set("proto.thinned.keep_every", 0)


def test_runtime_reconciler_and_honest_leak_accounting(cleanup):
    @register_reconciler
    class SendEverything(Reconciler):
        name = "send_everything"
        description = "Publishes Alice's whole block (perfect but leaks everything)."
        table_columns = ["published"]

        def attempt(self, a, b, attempt_no, prev, ctx, rng, bi):
            return AttemptResult(a.copy(), len(a), {}, [len(a)])

    c = cfg(reconciliation__method="send_everything", channel__bit_error_prob=0.02)
    r = run(c)
    assert r.summary["recon_verified"] is True
    assert r.summary["leak_bits"] >= r.summary["reconciled"]            # it leaked the entire key...
    assert r.summary["final_key_length"] == 0                           # ...so privacy amplification yields nothing


def test_external_plugin_file_loads_and_runs():
    qkd.load_plugin_file(EXAMPLE)
    assert "one_pass_parity" in registry.reconcilers.names()
    c = cfg(reconciliation__method="one_pass_parity", channel__bit_error_prob=0.01)
    c.set("reconciliation.max_retries", 8)      # a weak method needs more retries
    r = run(c)
    assert r.summary["recon_verified"] and r.summary["keys_match"]
    assert r.summary["recon_efficiency"] > 1.0                           # weaker than Shannon, counted honestly


def test_cli_plugin_flag(capsys):
    assert main(["--plugin", EXAMPLE, "run", "--set", "reconciliation.method=one_pass_parity",
                 "--set", "source.num_pulses=5000", "--set", "channel.bit_error_prob=0.01", "--set", "seed=1",
                 "--quiet"]) in (0, 2)
    main(["--plugin", EXAMPLE, "plugins"])
    assert "one_pass_parity" in capsys.readouterr().out
    assert main(["--plugin", "/nonexistent.py", "plugins"]) == 1


def test_plugin_validation_and_errors(cleanup):
    class Bad(Reconciler):
        name = "Bad Name"; description = "x"
    with pytest.raises(ValueError):
        registry.reconcilers.add(Bad())
    class NoDesc(Reconciler):
        name = "nodesc"
    with pytest.raises(ValueError):
        registry.reconcilers.add(NoDesc())
    with pytest.raises(KeyError):
        registry.protocols.get("nope")
    with pytest.raises(ValueError):
        SimConfig().set("protocol", "nope")
    with pytest.raises(KeyError):
        SimConfig().set("ec.cascade.nope", 1)


def test_plugin_options_have_help_and_gui_lists_them():
    for path, _, fld in SimConfig().iter_params():
        assert fld.metadata.get("help"), path
    assert any(p.startswith("ec.ldpc.") for p, _, _ in SimConfig().iter_params())


def test_old_v4_parameter_names_still_work():
    c = SimConfig()
    c.set("reconciliation.cascade_passes", 6)
    assert c.get("ec.cascade.passes") == 6
    c2 = SimConfig.from_dict({"reconciliation": {"method": "cascade", "max_iter": 50}})
    assert c2.get("ec.ldpc.max_iter") == 50 and c2.reconciliation.method == "cascade"

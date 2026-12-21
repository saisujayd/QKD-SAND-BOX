import numpy as np
import pytest
from qkd import SimConfig, preset, run, PRESETS
from qkd.theory import expected


def cfg(**kw):
    c = SimConfig(); c.set("seed", 5); c.set("source.num_pulses", 40_000)
    c.set("channel.channel_type", "ideal")
    for k, v in kw.items():
        c.set(k.replace("__", "."), v)
    return c


def test_ideal_channel_perfect_key():
    r = run(cfg())
    s = r.summary
    assert s["qber"] == 0 and s["keys_match"] is True and s["final_key_length"] > 0
    assert np.array_equal(r.arrays["secret_alice"], r.arrays["secret_bob"])


@pytest.mark.parametrize("p", [0.02, 0.05])
def test_bit_error_prob_is_the_qber(p):
    s = run(cfg(channel__bit_error_prob=p)).summary
    assert abs(s["true_remaining_error_rate"] - p) < 0.01


def test_intercept_resend_gives_25_percent_and_aborts():
    s = run(cfg(eve__attack="intercept_resend")).summary
    assert abs(s["qber"] - 0.25) < 0.02
    assert s["aborted"] and s["final_key_length"] == 0
    assert abs(s["eve_known_fraction"] - 0.5) < 0.02          # Eve right-basis half the time


def test_partial_eve_scales_with_interception():
    s = run(cfg(eve__attack="intercept_resend", eve__interception_prob=0.2)).summary
    assert abs(s["true_remaining_error_rate"] - 0.05) < 0.01


def test_fiber_loss_matches_theory():
    c = cfg(channel__channel_type="fiber", channel__distance_km=30)
    s = run(c).summary
    th = expected(c)
    assert abs(s["clicks"] - th["p_click"] * 40_000) < 5 * np.sqrt(40_000 * th["p_click"])


def test_misalignment_matches_sin_squared():
    s = run(cfg(channel__misalignment_deg=8)).summary
    assert abs(s["true_remaining_error_rate"] - np.sin(np.deg2rad(8)) ** 2) < 0.006


def test_dark_counts_add_errors_when_signal_is_weak():
    clean = run(cfg(channel__channel_type="fiber", channel__distance_km=100,
                    source__num_pulses=500_000)).summary
    dark = run(cfg(channel__channel_type="fiber", channel__distance_km=100,
                   detector__dark_count_prob=2e-3, source__num_pulses=500_000)).summary
    assert clean["true_remaining_error_rate"] < 0.001
    assert dark["true_remaining_error_rate"] > 0.06      # ~ 0.5 * dark/(signal+dark)


def test_weak_coherent_photon_statistics_and_penalty():
    c = cfg(source__source_type="weak_coherent", source__mean_photon_number=0.1,
            source__num_pulses=400_000)
    r = run(c)
    k = np.array(r.log.steps[2].metrics["multi-photon pulses"].rstrip("%"), dtype=float)
    assert abs(k / 100 - (1 - np.exp(-0.1) * 1.1)) < 0.002
    assert r.summary["final_key_length"] > 0
    # large mu over a lossy link: multi-photon pulses outnumber detections -> no secure key
    c.set("source.mean_photon_number", 2.0)
    c.set("channel.channel_type", "fiber"); c.set("channel.distance_km", 50)
    c.set("detector.efficiency", 0.2)
    assert run(c).summary["final_key_length"] == 0


def test_estimation_sample_is_removed_from_key():
    r = run(cfg())
    A = r.arrays
    assert len(A["remaining_alice"]) == len(A["sifted_alice"]) - r.summary["sample_size"]


def test_reproducible_with_seed_and_different_without():
    a, b = run(cfg()), run(cfg())
    assert np.array_equal(a.arrays["secret_alice"], b.arrays["secret_alice"])
    c = cfg(); c.seed = 6
    assert not np.array_equal(run(c).arrays["alice_bits"], a.arrays["alice_bits"])


def test_regression_streams_are_independent_when_seeded():
    """Original bug: one seed drove Bob's basis and his random outcomes identically,
    and Alice/Bob bases could coincide. Now each component has its own stream."""
    r = run(cfg())
    A = r.arrays
    agree = (A["alice_basis"] == A["bob_basis"]).mean()
    assert abs(agree - 0.5) < 0.01
    assert abs((A["alice_bits"] == A["bob_basis"]).mean() - 0.5) < 0.02


def test_tiny_or_total_loss_does_not_crash():
    s = run(cfg(channel__channel_type="fiber", channel__distance_km=2000, source__num_pulses=100)).summary
    assert s["aborted"] and s["final_key_length"] == 0


def test_phase_error_term_is_used_in_key_length():
    """Original privacy amplification ignored Eve's information from the QBER."""
    low = run(cfg(channel__bit_error_prob=0.005)).summary["final_key_length"]
    mid = run(cfg(channel__bit_error_prob=0.02)).summary["final_key_length"]
    high = run(cfg(channel__bit_error_prob=0.07)).summary["final_key_length"]
    assert low > mid > 0 and high == 0      # more noise -> less key, then none


@pytest.mark.parametrize("name", list(PRESETS))
def test_every_preset_runs_and_logs_all_steps(name):
    c = preset(name)
    if c.source.num_pulses > 100_000:
        c.set("source.num_pulses", 100_000)
    r = run(c)
    keys = [s.key for s in r.log.steps]
    assert keys[0] == "config" and keys[-1] == "summary"
    for v in ("summary", "detailed", "full"):
        assert r.report(v)
    import json; json.dumps(r.to_dict())

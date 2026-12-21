"""BB84 (Bennett-Brassard 1984): four states, two bases, keep matching bases."""

from __future__ import annotations

import numpy as np

from .. import quantum as q
from ..registry import register_protocol
from ..theory import xor_combine
from .base import Protocol, SiftResult


@register_protocol
class BB84(Protocol):
    name = "bb84"
    description = "BB84: Alice sends |0>,|1>,|+>,|-> (random basis); Bob guesses a basis; matching bases are kept."

    alice_title = "Alice draws random bits and bases"
    alice_what = ("For each pulse Alice flips two coins: the secret BIT she wants to send, and "
                  "the BASIS to encode it in (Z = rectilinear, X = diagonal).")
    encode_what = ("Each (bit, basis) pair becomes a polarisation qubit: bit 0→|0⟩ or |+⟩, "
                   "bit 1→|1⟩ or |−⟩. The state is stored as a real 2-component amplitude vector, "
                   "so rotations and measurements later are genuine linear algebra.")
    bob_what = ("Bob guesses a basis for each pulse and measures. Same basis as Alice → he reads "
                "her bit with certainty (if undisturbed). Different basis → the Born rule gives a "
                "50/50 random outcome. Pulses with no click carry no information.")
    sift_title = "Sifting (basis reconciliation)"
    sift_what = ("Over the public (authenticated) channel Bob announces WHICH pulses he detected "
                 "and the BASIS he used (never the bit). Alice says 'match' or 'no match'. "
                 "Only pulses with a click and equal bases are kept; the rest is thrown away.")
    sift_formula = "sifted length ≈ N · P(click) · P(same basis);   QBER ≈ channel errors + Eve + dark counts"

    def alice(self, cfg, opts, rng):
        n = cfg.source.num_pulses
        bits = (rng.random(n) < cfg.source.p_one).astype(np.uint8)
        basis = (rng.random(n) >= cfg.source.p_z_alice).astype(np.uint8)    # 0=Z, 1=X
        return bits, basis

    def encode(self, cfg, opts, bits, setting):
        return q.prepare(bits, setting), setting.copy()

    def sift(self, cfg, opts, bits, setting, bsetting, bob_raw, click):
        idx = np.nonzero(click & (setting == bsetting))[0]
        return SiftResult(idx, bits[idx], bob_raw[idx])

    def describe_alice(self, step, cfg, opts, bits, setting):
        step.param("P(basis = Z)", cfg.source.p_z_alice).param("P(bit = 1)", cfg.source.p_one)
        step.metric("fraction of bits equal to 1", float(bits.mean()))
        step.metric("fraction in Z basis", float((setting == 0).mean()))

    def state_labels(self, bits, setting, k):
        return [q.label(b, x) for b, x in zip(bits[:k], setting[:k])]

    def p_sift_label(self):
        return "basis-match probability"

    def theory(self, cfg, opts, base):
        s, c, ev, d = cfg.source, cfg.channel, cfg.eve, cfg.detector
        wz = s.p_z_alice * d.p_z_bob
        wx = (1 - s.p_z_alice) * (1 - d.p_z_bob)
        p_match = wz + wx
        th = np.deg2rad(c.misalignment_deg); sg = np.deg2rad(c.drift_sigma_deg)
        e_rot = (1 - np.cos(2 * th) * np.exp(-2 * sg ** 2)) / 2
        dep = 2 * c.depolarizing_prob / 3
        i = ev.interception_prob if ev.attack == "intercept_resend" else 0.0
        e_z = xor_combine(e_rot, c.bit_error_prob, c.pauli_x_prob, dep, i * (1 - ev.p_z_eve) * 0.5)
        e_x = xor_combine(e_rot, c.bit_error_prob, c.pauli_z_prob, dep, i * ev.p_z_eve * 0.5)
        e_sig = (wz * e_z + wx * e_x) / p_match if p_match > 0 else 0.0
        p_sig, p_click, pd = base["p_signal"], base["p_click"], d.dark_count_prob
        qber = (p_sig * e_sig + (1 - p_sig) * pd * 0.5) / p_click if p_click > 0 else 0.0
        return dict(p_sift=p_match, p_basis_match=p_match, expected_sifted=p_click * p_match * s.num_pulses,
                    qber=qber, e_z=e_z, e_x=e_x)

    def eve_knowledge(self, cfg, opts, eve, idx, bits, setting):
        att = eve.attacked[idx]
        known = att & (eve.basis[idx] == setting[idx])
        return dict(eve_known_mask=known, eve_attacked=att)

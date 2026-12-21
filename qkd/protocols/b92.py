"""
B92 (Bennett 1992): only TWO non-orthogonal states, |0> for bit 0 and |+> for bit 1.

Bob measures in Z or X at random. Outcome "1" is a *conclusive* event:
    measured Z and got 1  ->  the state cannot have been |0>   ->  bit 1
    measured X and got 1 (|->) ->  the state cannot have been |+>  ->  bit 0
Outcome "0" proves nothing and is discarded. On average only 25% of detections survive.
This file is also the reference example of how to write a protocol plugin.
"""

from __future__ import annotations

import numpy as np

from .. import quantum as q
from ..registry import register_protocol
from .base import Protocol, SiftResult


@register_protocol
class B92(Protocol):
    name = "b92"
    description = "B92: two non-orthogonal states (|0>, |+>); only 'conclusive' detections are kept (~25%)."

    alice_title = "Alice draws random bits (B92: the bit IS the setting)"
    alice_what = ("Alice only needs one coin per pulse, the secret bit. Bit 0 will be sent as |0⟩ and "
                  "bit 1 as |+⟩. These two states are NOT orthogonal, which is what makes B92 secure.")
    encode_what = ("bit 0 → |0⟩ (Z basis),  bit 1 → |+⟩ (X basis). Two non-orthogonal states: no measurement "
                   "can tell them apart with certainty, and an eavesdropper cannot copy them.")
    bob_what = ("Bob measures each pulse in Z or X at random. Z-measurement of |0⟩ always gives 0, of |+⟩ gives "
                "0 or 1 at random; X-measurement of |+⟩ always gives 0 (|+⟩), of |0⟩ gives |+⟩ or |−⟩. So an "
                "outcome '1' is only possible for one of the two states: it is conclusive.")
    sift_title = "Sifting (keep conclusive outcomes)"
    sift_what = ("Bob announces WHICH pulses gave a conclusive result (outcome 1), but not what he inferred. "
                 "Z-measured '1' ⇒ it was |+⟩ ⇒ bit 1. X-measured '1' (|−⟩) ⇒ it was |0⟩ ⇒ bit 0. "
                 "All other detections (outcome 0) are discarded.")
    sift_formula = "P(conclusive) = ½·[(1-p₁)(1-p_Z) + p₁·p_Z]  →  25% at the defaults;   sifted ≈ N · P(click) · P(conclusive)"

    def alice(self, cfg, opts, rng):
        bits = (rng.random(cfg.source.num_pulses) < cfg.source.p_one).astype(np.uint8)
        return bits, bits.copy()                  # setting == bit

    def encode(self, cfg, opts, bits, setting):
        # bit 0 -> |0> (Z basis, bit 0);  bit 1 -> |+> (X basis, bit 0)
        return q.prepare(np.zeros_like(bits), bits), bits.copy()

    def sift(self, cfg, opts, bits, setting, bsetting, bob_raw, click):
        idx = np.nonzero(click & (bob_raw == 1))[0]
        inferred = (bsetting[idx] == 0).astype(np.uint8)       # measured in Z -> bit 1 ; in X -> bit 0
        return SiftResult(idx, bits[idx], inferred)

    def describe_alice(self, step, cfg, opts, bits, setting):
        step.param("P(bit = 1)", cfg.source.p_one)
        step.metric("fraction of bits equal to 1", float(bits.mean()))
        step.note("source.p_z_alice is not used by B92: Alice has no basis choice.", "detailed")

    def setting_letters(self, setting):
        return "".join("Z" if b == 0 else "X" for b in setting)     # |0> is a Z state, |+> an X state

    def state_labels(self, bits, setting, k):
        return ["|0⟩" if b == 0 else "|+⟩" for b in bits[:k]]

    def p_sift_label(self):
        return "conclusive-event probability"

    def theory(self, cfg, opts, base):
        s, d = cfg.source, cfg.detector
        pz = d.p_z_bob
        p_conc = 0.5 * ((1 - s.p_one) * (1 - pz) + s.p_one * pz)
        noiseless = (cfg.eve.attack == "none" and cfg.channel.bit_error_prob == 0
                     and cfg.channel.pauli_x_prob == 0 and cfg.channel.pauli_z_prob == 0
                     and cfg.channel.depolarizing_prob == 0 and cfg.channel.misalignment_deg == 0
                     and cfg.channel.drift_sigma_deg == 0)
        p_click, p_sig, pd = base["p_click"], base["p_signal"], d.dark_count_prob
        # a dark click is conclusive 50% of the time and then wrong 50% of the time
        p_kept = p_sig * p_conc + (1 - p_sig) * pd * 0.5
        qber = ((1 - p_sig) * pd * 0.25 / p_kept if p_kept > 0 else 0.0) if noiseless else float("nan")
        return dict(p_sift=p_conc, expected_sifted=p_kept * s.num_pulses, qber=qber)

    def phase_error_bound(self, cfg, opts, e_bit):
        return e_bit, ("B92 has a different (stricter) security analysis than BB84. The BB84 relation "
                       "phase error = bit error is used here as a PLACEHOLDER, so the secret length shown "
                       "is optimistic. Replace phase_error_bound() with a B92 proof to fix this.")

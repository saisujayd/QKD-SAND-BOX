"""
pipeline.py
-----------
Runs a complete BB84 session and narrates every step into a :class:`StepLog`.

    Alice -> state preparation -> [Eve] -> channel -> Bob's detector
          -> sifting -> QBER estimation -> reconciliation -> privacy amplification
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field

import numpy as np

from . import optics, quantum as q, registry, theory
from . import protocols as _protocols, reconciliation as _reconciliation  # noqa: F401  (register built-ins)
from .config import SimConfig
from .privacy import amplify, secret_key_length
from .reconciliation import reconcile
from .reconciliation.reconcile import make_context
from .steplog import StepLog, bits_str

STAGES = ["config", "alice", "source", "eve", "channel", "bob", "sifting", "estimation",
          "reconciliation", "privacy", "summary"]


@dataclass
class SimulationResult:
    config: SimConfig
    log: StepLog
    summary: dict = field(default_factory=dict)
    arrays: dict = field(default_factory=dict)

    def report(self, verbosity: str | None = None) -> str:
        return self.log.to_text(verbosity)

    def to_dict(self) -> dict:
        return dict(config=self.config.to_dict(), summary=_plain(self.summary),
                    steps=self.log.to_list())


def _plain(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.integer,)): v = int(v)
        elif isinstance(v, (np.floating,)): v = float(v)
        elif isinstance(v, (np.bool_,)): v = bool(v)
        out[k] = v
    return out


def _rngs(seed):
    ss = np.random.SeedSequence(seed)
    names = ["alice", "source", "eve", "channel", "bob_basis", "detector", "sample", "recon", "privacy"]
    return dict(zip(names, (np.random.default_rng(s) for s in ss.spawn(len(names))))), ss.entropy


def run(cfg: SimConfig, log: StepLog | None = None, listener=None) -> SimulationResult:
    t_start = time.perf_counter()
    log = log or StepLog(cfg.log.verbosity)
    log.verbosity = cfg.log.verbosity
    if listener:
        log.on_step(listener)
    rng, entropy = _rngs(cfg.seed)
    S, C, E, D = cfg.source, cfg.channel, cfg.eve, cfg.detector
    EST, REC, PA, LG = cfg.estimation, cfg.reconciliation, cfg.privacy, cfg.log
    N = S.num_pulses
    pv = LG.preview_bits
    res = SimulationResult(cfg, log)
    A = res.arrays
    sm = res.summary
    sm.update(pulses=N, aborted=False, abort_reason="", final_key_length=0, keys_match=None)
    proto = registry.protocols.get(cfg.protocol)
    popts = cfg.plugin_options("proto", cfg.protocol)
    th = theory.expected(cfg)

    # ------------------------------------------------------------------ 1 config
    st = log.begin("config", "Simulation set-up",
                   "Everything below is driven by these parameters. Change any of them and rerun to "
                   "see how the result responds. The 'expected' values are textbook predictions to "
                   "compare against the simulated numbers.")
    st.param("random seed", cfg.seed if cfg.seed is not None else f"random ({entropy})")
    st.param("protocol", f"{proto.name}: {proto.description}")
    st.param("pulses sent", N).param("source", S.source_type)
    st.param("channel", C.channel_type).param("eavesdropper", E.attack)
    st.param("reconciliation", REC.method if REC.enabled else "disabled")
    if popts is not None:
        for f_ in dataclasses.fields(popts):
            st.param(f"protocol option {f_.name}", getattr(popts, f_.name))
    st.param("privacy amplification", "on" if PA.enabled else "off")
    st.metric("channel transmittance T (expected)", th["transmittance"])
    st.metric("click probability per pulse (expected)", th["p_click"])
    st.metric(proto.p_sift_label() + " (expected)", th["p_sift"])
    st.metric("expected sifted key length", th["expected_sifted"])
    st.metric("expected QBER", th["qber"])
    st.formula("T = 10^(-(α·L + extra)/10)   (fibre);   click prob = T·η  (single photon) or "
               "1 - exp(-μ·T·η)  (laser)")
    st.formula(proto.sift_formula)
    log.end(st)

    # ------------------------------------------------------------------ 2 alice
    bits, basis = proto.alice(cfg, popts, rng["alice"])
    A.update(alice_bits=bits, alice_basis=basis)
    st = log.begin("alice", proto.alice_title, proto.alice_what)
    proto.describe_alice(st, cfg, popts, bits, basis)
    st.show("Alice bits ", bits, pv)
    st.text("Alice setting", proto.setting_letters(basis[:pv]) + ("…" if N > pv else ""))
    log.end(st)

    # ------------------------------------------------------------------ 3 source
    psi0, tag0 = proto.encode(cfg, popts, bits, basis)
    pulses = optics.emit(S, psi0, tag0, rng["source"])
    A["alice_states"] = pulses.psi.copy()
    st = log.begin("source", "State preparation (photon source)", proto.encode_what)
    st.param("source type", S.source_type)
    if S.source_type == "weak_coherent":
        st.param("mean photon number μ", S.mean_photon_number)
        st.formula("photons per pulse ~ Poisson(μ):  P(0)=e^-μ,  P(≥2)=1-e^-μ(1+μ)")
        st.metric("empty pulses", f"{(pulses.photons == 0).mean():.3%}")
        st.metric("single-photon pulses", f"{(pulses.photons == 1).mean():.3%}")
        st.metric("multi-photon pulses", f"{(pulses.photons >= 2).mean():.3%}")
        st.note("Multi-photon pulses are a security hole: an attacker can split one photon off "
                "(photon-number-splitting) and learn the bit without disturbing the rest.", "detailed")
    else:
        st.note("Ideal source: exactly one photon in every pulse.")
    st.text("first states", " ".join(proto.state_labels(bits, basis, 12)) + " …")
    log.end(st)

    # ------------------------------------------------------------------ 4 eve
    pulses, eve = optics.eve_attack(E, pulses, rng["eve"])
    st = log.begin("eve", "Eavesdropper (Eve)",
                   "Eve sits on the line. If she intercepts, she must measure in a guessed basis "
                   "and send a new photon on. Wrong guess (50%) → she disturbs the state → "
                   "Bob later sees an error in 50% of those cases: 25% QBER per fully attacked pulse. "
                   "This disturbance is how BB84 detects eavesdropping.")
    if E.attack == "none":
        st.status = "skipped"
        st.note("No attack configured. Photons pass untouched.")
    else:
        att = eve.attacked
        st.param("attack", E.attack).param("interception probability", E.interception_prob)
        st.param("P(Eve uses Z)", E.p_z_eve)
        st.metric("pulses intercepted", int(att.sum()))
        st.metric("Eve basis correct (matches Alice)", int((att & (eve.basis == basis)).sum()))
        st.metric("Eve basis wrong → state disturbed", int((att & (eve.basis != basis)).sum()))
        st.formula("expected QBER caused by Eve = P(intercept) · ½ · ½ = P(intercept)/4")
        st.metric("expected QBER from Eve alone", E.interception_prob / 4 if E.p_z_eve == 0.5 else
                  th["qber"])
    log.end(st)
    A["eve_attacked"] = eve.attacked

    # ------------------------------------------------------------------ 5 channel
    sent_photons = pulses.photons.copy()
    pulses, cinfo = optics.channel_transmit(C, pulses, rng["channel"])
    st = log.begin("channel", "Quantum channel: loss and noise",
                   "Each photon survives with probability T. Surviving photons can be rotated "
                   "(misalignment/drift) or hit by Pauli errors, changing the polarisation Bob "
                   "will see.")
    st.param("channel type", C.channel_type)
    if C.channel_type != "ideal":
        st.param("distance (km)", C.distance_km)
    if C.channel_type == "fiber":
        st.param("attenuation (dB/km)", C.attenuation_db_per_km)
        st.formula(f"loss = {C.attenuation_db_per_km}·{C.distance_km} + {C.extra_loss_db} = "
                   f"{C.attenuation_db_per_km * C.distance_km + C.extra_loss_db:.3g} dB   →   "
                   f"T = 10^(-loss/10) = {cinfo['transmittance']:.5g}")
    elif C.channel_type == "free_space":
        st.formula("T = (rx aperture / beam size at receiver)² · 10^(-atmosphere/10)")
    for name in ("bit_error_prob", "pauli_x_prob", "pauli_z_prob", "depolarizing_prob",
                 "misalignment_deg", "drift_sigma_deg"):
        if getattr(C, name):
            st.param(name, getattr(C, name))
    st.metric("transmittance T", cinfo["transmittance"])
    st.metric("photons entering", int(sent_photons.sum()))
    st.metric("photons surviving", int(pulses.photons.sum()))
    st.metric("pulses with ≥1 surviving photon", int((pulses.photons >= 1).sum()))
    if C.misalignment_deg:
        st.formula(f"rotation by θ gives error sin²θ = {np.sin(np.deg2rad(C.misalignment_deg))**2:.4%} in both bases")
    if th["transmittance"] < 1e-3:
        st.warn("Very high loss: almost no photons will reach Bob. Reduce distance or loss, or send more pulses.")
    log.end(st)

    # ------------------------------------------------------------------ 6 bob
    bob_basis = proto.bob_setting(cfg, popts, N, rng["bob_basis"])
    bob_bits, click, dark = optics.detect(D, pulses, bob_basis, rng["detector"])
    A.update(bob_basis=bob_basis, bob_bits=bob_bits, click=click, dark=dark)
    st = log.begin("bob", "Bob chooses bases and measures", proto.bob_what)
    st.param("P(Bob uses Z)", D.p_z_bob).param("detector efficiency η", D.efficiency)
    st.param("dark count probability", D.dark_count_prob)
    st.formula("P(outcome 1) = |⟨1|ψ⟩|² in Z basis;   |⟨−|ψ⟩|² = |a−b|²/2 in X basis")
    clicks = int(click.sum())
    st.metric("clicks (detections)", clicks)
    st.metric("pulses lost / undetected", N - clicks)
    st.metric("detection rate", clicks / N)
    st.metric("expected detection rate", th["p_click"])
    if D.dark_count_prob > 0:
        st.metric("dark-count clicks", int(dark.sum()))
        st.note("A dark click delivers a random bit, so it is wrong 50% of the time when bases match. "
                "At long distance, where real signal is rare, dark counts dominate the QBER.", "detailed")
    st.text("Bob basis", "".join("Z" if b == 0 else "X" for b in bob_basis[:pv]))
    K = min(LG.trace_photons, N)
    rows = []
    for i in range(K):
        rows.append([i, proto.state_labels(bits[i:i + 1], basis[i:i + 1], 1)[0],
                     int(eve.attacked[i]) and "intercepted" or "-",
                     int(sent_photons[i]), int(pulses.photons[i]), "ZX"[bob_basis[i]],
                     ("click" if click[i] else "—"), (int(bob_bits[i]) if click[i] else "—")])
    st.table(f"Trace of the first {K} pulses",
             ["#", "Alice sent", "Eve", "photons sent", "reaching Bob", "Bob basis", "detector", "Bob bit"],
             rows, level="full")
    log.end(st)

    # ------------------------------------------------------------------ 7 sifting
    sift = proto.sift(cfg, popts, bits, basis, bob_basis, bob_bits, click)
    idx, sa, sb = sift.idx, sift.alice_key, sift.bob_key
    A.update(sift_idx=idx, sifted_alice=sa, sifted_bob=sb)
    sm.update(clicks=clicks, sifted=len(idx))
    st = log.begin("sifting", proto.sift_title, proto.sift_what)
    st.metric("pulses detected", clicks)
    st.metric("of those, kept (" + proto.p_sift_label() + ")", len(idx))
    st.metric("sifted key length", len(idx))
    st.metric("sifting efficiency (sifted / sent)", len(idx) / N)
    st.metric("expected sifted length", th["expected_sifted"])
    st.show("Alice sifted", sa, pv); st.show("Bob sifted  ", sb, pv)
    if len(idx):
        mism = np.nonzero(sa != sb)[0]
        st.text("errors marked (^)", "".join("^" if sa[i] != sb[i] else "." for i in range(min(pv, len(sa)))))
    log.end(st)
    if len(idx) == 0:
        return _abort(res, log, "No sifted bits: nothing reached Bob (too much loss).", t_start,
                      ["estimation", "reconciliation", "privacy"], th)

    # Eve's knowledge of the sifted key (protocol-specific; simulation only)
    sm["eve_known_fraction"] = float("nan"); sm["eve_guess_accuracy"] = float("nan")
    if E.attack == "none":
        sm["eve_known_fraction"] = 0.0; sm["eve_guess_accuracy"] = 0.5
    else:
        ek = proto.eve_knowledge(cfg, popts, eve, idx, bits, basis)
        if ek is not None:
            known, att = ek["eve_known_mask"], ek["eve_attacked"]
            guess = np.where(att, eve.outcome[idx], rng["eve"].integers(0, 2, len(idx)))
            sm["eve_known_fraction"] = float(known.mean())
            sm["eve_guess_accuracy"] = float((guess == sa).mean())

    # ------------------------------------------------------------------ 8 estimation
    L = len(sa)
    k = int(round(EST.sample_fraction * L)) if EST.sample_mode == "fraction" else EST.sample_count
    k = int(min(max(k, EST.min_sample), L))
    if k >= L and L > 1:
        k = L - 1
    sample = np.sort(rng["sample"].choice(L, size=k, replace=False))
    err = int((sa[sample] != sb[sample]).sum())
    qber = err / k
    rem = np.ones(L, dtype=bool); rem[sample] = False
    ra, rb = sa[rem], sb[rem]
    n_rem = len(ra)
    if EST.finite_size_bound and n_rem > 0:
        margin = float(np.sqrt((n_rem + k) * np.log(1.0 / EST.eps_est) / (2.0 * k * n_rem)))
    else:
        margin = 0.0
    q_up = min(0.5, qber + margin)
    A.update(sample_idx=sample, remaining_alice=ra, remaining_bob=rb)
    true_remaining_errors = int((ra != rb).sum())
    sm.update(qber=qber, qber_upper=q_up, qber_expected=th["qber"], sample_size=k, sample_errors=err,
              remaining=n_rem, true_remaining_error_rate=(true_remaining_errors / n_rem if n_rem else 0.0))
    st = log.begin("estimation", "Parameter estimation: measuring the QBER",
                   "Alice and Bob publicly compare a random subset of the sifted key. The fraction of "
                   "mismatches is the Quantum Bit Error Rate (QBER). Those bits are now public, so "
                   "they are discarded. A high QBER means noise or an eavesdropper.")
    st.param("sample mode", EST.sample_mode)
    st.param("abort threshold", EST.abort_qber)
    st.metric("bits revealed", k)
    st.metric("errors found", err)
    st.metric("measured QBER", qber)
    st.metric("expected QBER (theory)", th["qber"])
    if EST.finite_size_bound:
        st.formula(f"Serfling-type bound: QBER_upper = QBER + sqrt((n+k)·ln(1/ε) / (2·k·n)) = "
                   f"{qber:.4f} + {margin:.4f} = {q_up:.4f}   (ε={EST.eps_est:g}, n={n_rem}, k={k})")
        st.metric("QBER upper bound used for security", q_up)
        st.note("The remaining key's true error rate is only statistically bounded by the sample. "
                "Small samples → wide margin → shorter secret key.", "detailed")
    st.metric("remaining key length", n_rem)
    st.metric("[sim only] true error rate of remaining key", sm["true_remaining_error_rate"])
    st.text("sampled positions", ", ".join(map(str, sample[:12])) + (" …" if k > 12 else ""))
    if E.attack != "none" and not np.isnan(sm["eve_known_fraction"]):
        st.metric("[sim only] Eve knows this fraction of sifted bits for certain", sm["eve_known_fraction"])
    if qber > EST.abort_qber:
        st.status = "aborted"
        st.warn(f"QBER {qber:.2%} exceeds the abort threshold {EST.abort_qber:.2%}. In a real system "
                "Alice and Bob would conclude the channel is too noisy or compromised and discard "
                "everything.")
        log.end(st)
        return _abort(res, log, f"QBER {qber:.2%} > {EST.abort_qber:.2%}", t_start,
                      ["reconciliation", "privacy"], th, announced=True)
    st.note(f"QBER {qber:.2%} is below the abort threshold ({EST.abort_qber:.2%}): continue.")
    log.end(st)
    if n_rem == 0:
        return _abort(res, log, "No bits left after sampling.", t_start,
                      ["reconciliation", "privacy"], th, announced=True)

    # ------------------------------------------------------------------ 9 reconciliation
    st = log.begin("reconciliation", "Information reconciliation (error correction)",
                   "Bob's key still differs from Alice's in a few positions. They fix this over the public "
                   "channel while leaking as little as possible. Everything published counts as "
                   "information Eve may hold and must be removed in the next step.")
    if not REC.enabled:
        st.status = "skipped"
        st.note("Disabled in the parameters: keys are used uncorrected (they will not match).")
        ka, kb, leak = ra, rb, 0
        sm.update(recon_verified=False, leak_bits=0, recon_efficiency=float("nan"))
    else:
        q_ec = max(qber, 1.0 / k)        # a sample with 0 errors does not prove the key is error-free
        if q_ec > qber:
            st.note(f"Sample showed {err} errors in {k} bits; error correction is designed for at least "
                    f"1/{k} = {q_ec:.4f} because zero observed errors cannot guarantee zero errors.", "detailed")
        method = registry.reconcilers.get(REC.method)
        mopts = cfg.plugin_options("ec", REC.method)
        r = reconcile(ra, rb, q_ec, REC, rng["recon"], options=mopts)
        ka, kb, leak = r.alice_key, r.bob_key, r.leaked_bits
        st.param("method", f"{REC.method}: {method.description}").param("block size", REC.block_size)
        st.param("verification tag bits", REC.verify_bits).param("max retries", REC.max_retries)
        if mopts is not None:
            for f_ in dataclasses.fields(mopts):
                st.param(f"{REC.method}.{f_.name}", getattr(mopts, f_.name))
        st.formula("Shannon limit: at least n·h(QBER) bits must be revealed, "
                   "h(p) = -p·log2 p - (1-p)·log2(1-p)")
        method.describe(r.ctx, st)                       # the method narrates its own choices
        rows = []
        for b in r.blocks:
            for ai, a_ in enumerate(b.attempts):
                rows.append([b.index, ai + 1, *a_["row"], "PASS" if a_["verified"] else "fail", b.true_errors])
        cols = ["block", "try", *method.table_columns, "hash check", "true errors"]
        st.table("Per-block record", cols, rows, level="full" if len(rows) > 12 else "detailed")
        method.after(r.ctx, r, st)                       # optional method-specific tables
        st.metric("blocks", len(r.blocks))
        st.metric("blocks verified", sum(b.verified for b in r.blocks))
        st.metric("errors corrected (true)", sum(b.errors_corrected for b in r.blocks))
        st.metric("syndrome / parity bits leaked", r.syndrome_bits)
        st.metric("verification tag bits leaked", r.verify_bits)
        st.metric("TOTAL leaked", r.leaked_bits)
        h = float(q.binary_entropy(qber)) if qber > 0 else 0
        st.metric("Shannon minimum n·h(QBER)", n_rem * h)
        true_q = sm["true_remaining_error_rate"]
        f_true = r.syndrome_bits / (len(ra) * float(q.binary_entropy(true_q))) if true_q > 0 else float("nan")
        r.efficiency = f_true
        st.metric("efficiency f = syndrome bits / (n·h(true error rate))", f_true)
        if not true_q > 0.0:
            st.note("No residual errors in this key, so f is undefined.", "detailed")
        st.metric("corrected key length", r.n_out)
        st.show("Alice key", ka, pv); st.show("Bob corrected", kb, pv)
        if r.discarded_bits:
            st.warn(f"{r.discarded_bits} bits in blocks that failed verification were discarded "
                    "(their leaked bits are still counted).")
        if not r.verified:
            st.status = "warning" if r.n_out else "aborted"
        sm.update(recon_verified=r.verified, leak_bits=leak, recon_efficiency=r.efficiency,
                  recon_blocks_failed=sum(not b.verified for b in r.blocks), reconciled=r.n_out)
        A.update(reconciled_alice=ka, reconciled_bob=kb)
        res.arrays["recon"] = r
    log.end(st)

    # ------------------------------------------------------------------ 10 privacy
    st = log.begin("privacy", "Privacy amplification",
                   "Eve may know part of the key: bits leaked while correcting errors, bits she learned "
                   "by eavesdropping, and (with a laser) bits from multi-photon pulses. Hashing the key "
                   "with a random Toeplitz matrix squeezes that knowledge out and leaves a shorter, "
                   "uniformly random secret key.")
    sm["final_key_length"] = 0
    if not PA.enabled:
        st.status = "skipped"; st.note("Disabled in the parameters: no secret key is produced.")
    elif len(ka) == 0:
        st.status = "aborted"; st.warn("No reconciled key available, nothing to amplify.")
    else:
        D_mp = 0.0
        if S.source_type == "weak_coherent" and PA.multiphoton_penalty:
            Q = clicks / N
            D_mp = min(1.0, th["p_multi_photon"] / Q) if Q > 0 else 1.0
        e_use, pnote = proto.phase_error_bound(cfg, popts, q_up if EST.finite_size_bound else qber)
        if pnote:
            st.warn(pnote)
        kl = secret_key_length(len(ka), e_use, leak, PA.eps_sec, PA.eps_cor, D_mp, PA.extra_margin_bits)
        st.param("ε secrecy", PA.eps_sec).param("ε correctness", PA.eps_cor)
        st.param("extra margin (bits)", PA.extra_margin_bits)
        st.formula("ℓ = n(1-Δ)[1 - h(e/(1-Δ))] + nΔ·0 - leak_EC - log2(2/ε_cor) - 2·log2(1/ε_sec) - margin")
        st.table("Where the bits go", ["term", "bits"],
                 [["reconciled key n", f"{kl['n']}"],
                  ["− Eve's possible info  n·h(e)" + (" (+ multi-photon)" if D_mp else ""),
                   f"{kl['eve_info_bits']:.1f}"],
                  ["− leaked in error correction", f"{kl['leak_bits']:.0f}"],
                  ["− secrecy term 2·log2(1/ε_sec)", f"{kl['security_term']:.1f}"],
                  ["− correctness term log2(2/ε_cor)", f"{kl['correctness_term']:.1f}"],
                  ["− extra margin", f"{kl['extra_margin']}"],
                  ["= secret length ℓ (floored at 0)", f"{kl['length']}"]], level="summary")
        if D_mp:
            st.metric("multi-photon tagged fraction Δ", D_mp)
        st.metric("phase-error bound used e", e_use)
        st.metric("secret key length ℓ", kl["length"])
        sm.update(pa_raw_length=kl["raw"], eve_info_bits=kl["eve_info_bits"])
        if kl["length"] == 0:
            st.status = "aborted"
            st.warn("The key is consumed entirely by Eve's possible information and the leakage: "
                    "no secure key can be extracted. Try more pulses, lower noise, a tighter code "
                    "(Cascade), or relax ε / the finite-size bound.")
        else:
            pa = amplify(ka, kb, kl["length"], rng["privacy"])
            sm["final_key_length"] = kl["length"]
            sm["keys_match"] = pa["equal"]
            A.update(secret_alice=pa["alice"], secret_bob=pa["bob"], toeplitz_seed=pa["seed"])
            st.metric("Toeplitz seed (public) length", len(pa["seed"]))
            st.metric("compression  ℓ / n", kl["length"] / len(ka))
            st.show("Alice secret key", pa["alice"], pv); st.show("Bob secret key  ", pa["bob"], pv)
            st.metric("Alice's and Bob's keys identical", pa["equal"])
            if not pa["equal"]:
                st.warn("The keys differ: reconciliation left residual errors (hash collision or disabled).")
    log.end(st)

    return _finish(res, log, t_start, th)


# ----------------------------------------------------------------------------

def _abort(res, log, reason, t_start, skipped, th, announced=False):
    sm = res.summary
    sm.update(aborted=True, abort_reason=reason)
    sm.setdefault("qber", float("nan"))
    for key in skipped:
        st = log.begin(key, {"estimation": "Parameter estimation", "reconciliation": "Information reconciliation",
                             "privacy": "Privacy amplification"}[key], f"Not run: {reason}")
        st.status = "skipped"
        log.end(st)
    return _finish(res, log, t_start, th)


def _finish(res, log, t_start, th):
    sm, cfg = res.summary, res.config
    N = cfg.source.num_pulses
    sm["runtime_s"] = time.perf_counter() - t_start
    sm["key_rate_per_pulse"] = sm["final_key_length"] / N
    st = log.begin("summary", "Result",
                   "Bottom line of the session.")
    if sm["aborted"]:
        st.status = "aborted"
        st.warn(f"Protocol aborted: {sm['abort_reason']}. No key produced.")
    elif sm["final_key_length"] == 0:
        st.status = "aborted"
        st.warn("The protocol ran but no secret bits could be extracted.")
    else:
        st.note(f"Secret key of {sm['final_key_length']} bits generated "
                f"({'identical on both sides' if sm['keys_match'] else 'MISMATCH between Alice and Bob'}).")
    st.metric("pulses sent", N)
    st.metric("detected", sm.get("clicks", 0))
    st.metric("sifted", sm.get("sifted", 0))
    if "qber" in sm and not np.isnan(sm["qber"]):
        st.metric("QBER measured / expected", f"{sm['qber']:.4f} / {th['qber']:.4f}")
    st.metric("reconciled", sm.get("reconciled", 0))
    st.metric("bits leaked in reconciliation", sm.get("leak_bits", 0))
    st.metric("final secret key bits", sm["final_key_length"])
    st.metric("secret bits per pulse sent", sm["key_rate_per_pulse"])
    if cfg.eve.attack != "none" and not np.isnan(sm.get("eve_known_fraction", float("nan"))):
        st.metric("[sim only] Eve certain about sifted bits", sm["eve_known_fraction"])
    st.metric("run time (s)", sm["runtime_s"])
    log.end(st)
    return res

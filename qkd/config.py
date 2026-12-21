"""
config.py
---------
Every tunable parameter of the simulator lives here, with its type, range,
unit and a plain-English explanation.  The GUI, the CLI (``--set a.b=c``),
JSON files and the parameter sweeps are all generated from this single
source of truth, so adding a parameter here makes it available everywhere.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass, field, fields
from typing import Any, Iterator

from . import registry


def choices_of(md) -> list | None:
    """Allowed values of a parameter. ``choices`` may be a list or a function (plugin lists)."""
    c = md.get("choices")
    return list(c() if callable(c) else c) if c else None


def P(default, help: str, *, min=None, max=None, choices=None, unit: str = "",
      label: str | None = None):
    """Declare a parameter: default value + metadata used by GUI/CLI/validation."""
    return field(default=default, metadata=dict(
        help=help, min=min, max=max, choices=choices, unit=unit, label=label))


# ----------------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------------

@dataclass
class SourceConfig:
    """Alice: random data and the photon source."""
    num_pulses: int = P(100_000, "Number of pulses Alice sends.", min=10, max=5_000_000,
                        label="Pulses sent")
    source_type: str = P("single_photon",
                         "single_photon: ideal source, exactly 1 photon per pulse. "
                         "weak_coherent: laser pulses, photon number ~ Poisson(mu) "
                         "(some pulses are empty, some hold several photons).",
                         choices=["single_photon", "weak_coherent"])
    mean_photon_number: float = P(0.5, "Mean photon number mu per pulse (weak_coherent only).",
                                  min=0.001, max=10.0, label="Mean photon number mu")
    p_z_alice: float = P(0.5, "Probability Alice picks the Z (rectilinear) basis. "
                              "0.5 is the standard BB84; other values give an efficient/biased BB84.",
                         min=0.0, max=1.0, label="P(Alice uses Z)")
    p_one: float = P(0.5, "Probability that Alice's raw bit is 1.", min=0.0, max=1.0,
                     label="P(bit = 1)")


@dataclass
class ChannelConfig:
    """The quantum channel between Alice and Bob."""
    channel_type: str = P("fiber", "ideal: no loss. fiber: exponential loss in dB/km. "
                                   "free_space: geometric beam spreading + atmosphere.",
                          choices=["ideal", "fiber", "free_space"])
    distance_km: float = P(10.0, "Link length.", min=0.0, max=2000.0, unit="km")
    attenuation_db_per_km: float = P(0.20, "Fibre attenuation (0.2 dB/km at 1550 nm).",
                                     min=0.0, max=10.0, unit="dB/km")
    extra_loss_db: float = P(0.0, "Additional fixed loss (connectors, coupling, filters).",
                             min=0.0, max=60.0, unit="dB")
    # free space
    tx_aperture_cm: float = P(10.0, "Transmitter aperture diameter (free_space).", min=0.1,
                              max=500.0, unit="cm")
    rx_aperture_cm: float = P(30.0, "Receiver aperture diameter (free_space).", min=0.1,
                              max=500.0, unit="cm")
    divergence_urad: float = P(20.0, "Beam divergence half-angle (free_space).", min=0.0,
                               max=10_000.0, unit="urad")
    atmosphere_db_per_km: float = P(0.05, "Atmospheric attenuation (free_space).", min=0.0,
                                    max=50.0, unit="dB/km")
    # errors
    bit_error_prob: float = P(0.0, "Binary-symmetric error: probability that the encoded bit is flipped "
                                   "in whichever basis it was sent (|0>↔|1> or |+>↔|->). "
                                   "QBER equals this value. The easiest knob for adding noise.",
                              min=0.0, max=1.0, label="Bit-error probability")
    pauli_x_prob: float = P(0.0, "Pauli-X error probability: flips |0>↔|1>, so it only hurts Z-basis "
                                 "photons (|+> and |-> are unchanged).", min=0.0, max=1.0)
    pauli_z_prob: float = P(0.0, "Pauli-Z (phase-flip) error probability: flips |+>↔|->, so it only "
                                 "hurts X-basis photons.", min=0.0, max=1.0)
    depolarizing_prob: float = P(0.0, "Probability the photon suffers a random Pauli error X, Y or Z "
                                      "(each 1/3). QBER = 2/3 of this value.", min=0.0, max=1.0)
    misalignment_deg: float = P(0.0, "Fixed polarisation rotation between Alice and Bob's reference "
                                     "frames. Gives QBER = sin^2(angle) in both bases.",
                                min=-90.0, max=90.0, unit="deg")
    drift_sigma_deg: float = P(0.0, "Random per-pulse polarisation jitter (Gaussian sigma).",
                               min=0.0, max=90.0, unit="deg")


@dataclass
class EveConfig:
    """The eavesdropper."""
    attack: str = P("none", "none: no attacker. intercept_resend: Eve measures photons in a random "
                            "basis and resends what she saw.", choices=["none", "intercept_resend"])
    interception_prob: float = P(1.0, "Fraction of pulses Eve attacks.", min=0.0, max=1.0)
    p_z_eve: float = P(0.5, "Probability Eve measures in the Z basis.", min=0.0, max=1.0,
                       label="P(Eve uses Z)")


@dataclass
class DetectorConfig:
    """Bob: basis choice and single-photon detectors."""
    p_z_bob: float = P(0.5, "Probability Bob measures in the Z basis.", min=0.0, max=1.0,
                       label="P(Bob uses Z)")
    efficiency: float = P(1.0, "Detector quantum efficiency.", min=0.0, max=1.0)
    dark_count_prob: float = P(0.0, "Probability per pulse of a false click (dark count). "
                                    "A dark click gives a random bit, so it adds errors.",
                               min=0.0, max=0.5)


@dataclass
class EstimationConfig:
    """Parameter estimation (QBER) and abort rule."""
    sample_mode: str = P("fraction", "fraction: reveal a fraction of the sifted key; "
                                     "count: reveal a fixed number of bits.",
                         choices=["fraction", "count"])
    sample_fraction: float = P(0.10, "Fraction of the sifted key revealed to estimate QBER.",
                               min=0.001, max=0.9)
    sample_count: int = P(1000, "Number of bits revealed (count mode).", min=1, max=10_000_000)
    min_sample: int = P(100, "Never reveal fewer than this many bits.", min=1, max=1_000_000)
    finite_size_bound: bool = P(True, "Use a statistical upper bound on QBER (Hoeffding) for the "
                                      "security calculation, instead of the raw estimate.")
    eps_est: float = P(1e-6, "Failure probability of the QBER upper bound.", min=1e-30, max=0.5)
    abort_qber: float = P(0.11, "Abort the protocol if the measured QBER exceeds this "
                                "(BB84 theoretical limit is about 11%).", min=0.0, max=0.5)


@dataclass
class ReconciliationConfig:
    """Information reconciliation: settings shared by every method. Method-specific settings
    live in the plugin's own options (paths ``ec.<method>.<parameter>``)."""
    enabled: bool = P(True, "Run error correction.")
    method: str = P("ldpc", "Error-correction method. Every registered plugin is listed; each has its "
                            "own extra parameters under ec.<method>.*  (ldpc: one-way syndrome decoding; "
                            "cascade: interactive parity + binary search).",
                    choices=lambda: registry.reconcilers.names())
    block_size: int = P(4000, "Target block length in bits (the key is cut into blocks of this size).",
                        min=20, max=100_000)
    qber_margin: float = P(0.10, "Safety margin: the method is designed for QBER*(1+margin).", min=0.0,
                           max=2.0)
    max_retries: int = P(3, "If a block fails verification, retry (the method decides how: stronger code, "
                            "more passes...) this many times. Every retry leaks more bits.", min=0, max=10)
    verify_bits: int = P(64, "Length of the universal-hash tag used to verify each block "
                             "(counted as leaked information).", min=8, max=256)


@dataclass
class PrivacyConfig:
    """Privacy amplification."""
    enabled: bool = P(True, "Compress the corrected key into the final secret key.")
    eps_sec: float = P(1e-9, "Secrecy parameter epsilon.", min=1e-30, max=0.5)
    eps_cor: float = P(1e-12, "Correctness parameter (hash collision probability).", min=1e-30,
                       max=0.5)
    extra_margin_bits: int = P(0, "Extra safety margin subtracted from the key length.", min=0,
                               max=10_000_000)
    multiphoton_penalty: bool = P(True, "weak_coherent only: subtract the bits that multi-photon pulses "
                                        "may have leaked to a photon-number-splitting attacker.")


@dataclass
class LogConfig:
    """What the step log shows (does not change the physics)."""
    verbosity: str = P("detailed", "summary: one block per stage. detailed: + parameters, formulas and "
                                   "data previews. full: + per-photon trace and per-LDPC-block detail.",
                       choices=["summary", "detailed", "full"])
    preview_bits: int = P(48, "How many bits of each key to show in previews.", min=8, max=1000)
    trace_photons: int = P(12, "Number of photons shown in the per-photon trace table.", min=1,
                           max=200)


@dataclass
class SimConfig:
    seed: int | None = P(None, "Master random seed (empty = different every run). One seed drives "
                               "independent random streams for every component.", min=0,
                         max=2**31 - 1)
    protocol: str = P("bb84", "QKD protocol: how bits are encoded, measured and sifted. Every registered "
                              "protocol plugin is listed; its extra parameters are under proto.<name>.*",
                      choices=lambda: registry.protocols.names())
    source: SourceConfig = field(default_factory=SourceConfig)
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    eve: EveConfig = field(default_factory=EveConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    estimation: EstimationConfig = field(default_factory=EstimationConfig)
    reconciliation: ReconciliationConfig = field(default_factory=ReconciliationConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    log: LogConfig = field(default_factory=LogConfig)
    # plugin-specific parameters: options["ec"][name] / options["proto"][name] are small dataclasses
    options: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ plugins
    _GROUPS = {"ec": "reconcilers", "proto": "protocols"}

    def _sync(self):
        """Make sure every registered plugin that declares ``Options`` has its options object."""
        for grp, reg_name in self._GROUPS.items():
            bucket = self.options.setdefault(grp, {})
            for name, plugin in getattr(registry, reg_name).items():
                if getattr(plugin, "Options", None) is not None and name not in bucket:
                    bucket[name] = plugin.Options()

    def plugin_options(self, group: str, name: str):
        """The options object of a plugin (None if it declares none)."""
        self._sync()
        return self.options.get(group, {}).get(name)

    # ------------------------------------------------------------------ utils
    def to_dict(self) -> dict:
        self._sync()
        return dataclasses.asdict(self)

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), indent=2, **kw)

    @classmethod
    def from_dict(cls, d: dict) -> "SimConfig":
        cfg = cls()

        def walk(prefix, node):
            for k, v in node.items():
                path = k if not prefix else f"{prefix}.{k}"
                if k == "options" and not prefix:
                    walk("", v)                    # {"ec": {"cascade": {...}}} -> ec.cascade.x
                elif isinstance(v, dict):
                    walk(path, v)
                else:
                    cfg.set(path, v)
        walk("", d)
        return cfg

    def copy(self) -> "SimConfig":
        return copy.deepcopy(self)

    def iter_params(self) -> Iterator[tuple[str, Any, dataclasses.Field]]:
        """Yield (dotted_path, current_value, field) for every parameter."""
        self._sync()
        for f in fields(self):
            if f.name == "options":
                continue
            v = getattr(self, f.name)
            if dataclasses.is_dataclass(v):
                for g in fields(v):
                    yield f"{f.name}.{g.name}", getattr(v, g.name), g
            else:
                yield f.name, v, f
        for grp in self._GROUPS:                           # plugin options
            for name, opts in self.options.get(grp, {}).items():
                for g in fields(opts):
                    yield f"{grp}.{name}.{g.name}", getattr(opts, g.name), g

    # parameters that moved into plugin options in v5 (old saved configs keep working)
    _ALIASES = {"reconciliation.cascade_passes": "ec.cascade.passes",
                "reconciliation.cascade_k1_factor": "ec.cascade.k1_factor",
                "reconciliation.auto_code": "ec.ldpc.auto_code",
                "reconciliation.efficiency_f": "ec.ldpc.efficiency_f",
                "reconciliation.manual_dv": "ec.ldpc.manual_dv",
                "reconciliation.manual_dc": "ec.ldpc.manual_dc",
                "reconciliation.max_iter": "ec.ldpc.max_iter",
                "reconciliation.normalization": "ec.ldpc.normalization",
                "reconciliation.code_seed": "ec.ldpc.code_seed"}

    def _locate(self, path: str):
        path = self._ALIASES.get(path, path)
        parts = path.split(".")
        if parts[0] in self._GROUPS:
            self._sync()
            if len(parts) != 3 or parts[1] not in self.options.get(parts[0], {}):
                avail = [f"{parts[0]}.{n}.*" for n in self.options.get(parts[0], {})]
                raise KeyError(f"Unknown parameter '{path}'. Plugin options available: {avail}")
            obj = self.options[parts[0]][parts[1]]
            fld = {f.name: f for f in fields(obj)}.get(parts[2])
            if fld is None:
                raise KeyError(f"Unknown parameter '{path}'")
            return obj, fld
        obj = self
        for p in parts[:-1]:
            if not hasattr(obj, p):
                raise KeyError(f"Unknown parameter '{path}'")
            obj = getattr(obj, p)
        name = parts[-1]
        fld = {f.name: f for f in fields(obj)}.get(name)
        if fld is None or dataclasses.is_dataclass(getattr(obj, name)):
            raise KeyError(f"Unknown parameter '{path}'")
        return obj, fld

    def get(self, path: str):
        obj, fld = self._locate(path)
        return getattr(obj, fld.name)

    def set(self, path: str, value) -> None:
        """Set a parameter by dotted path, coercing and validating the value."""
        obj, fld = self._locate(path)
        setattr(obj, fld.name, coerce(path, fld, value))


def coerce(path: str, fld: dataclasses.Field, value):
    """Convert ``value`` to the parameter's type and check its range."""
    md = fld.metadata
    default = fld.default
    if default is None and (value is None or (isinstance(value, str)
                                              and value.strip().lower() in ("", "none", "null"))):
        return None
    if isinstance(default, bool):
        if isinstance(value, str):
            v = value.strip().lower()
            if v in ("1", "true", "yes", "on"): value = True
            elif v in ("0", "false", "no", "off"): value = False
            else: raise ValueError(f"{path}: expected true/false, got '{value}'")
        value = bool(value)
    elif isinstance(default, int) or (default is None and fld.name == "seed"):
        try:
            value = int(float(value))
        except (TypeError, ValueError):
            raise ValueError(f"{path}: expected an integer, got '{value}'")
    elif isinstance(default, float):
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{path}: expected a number, got '{value}'")
    elif isinstance(default, str):
        value = str(value)
    ch = choices_of(md)
    if ch and value not in ch:
        raise ValueError(f"{path}: must be one of {ch}, got '{value}'")
    lo, hi = md.get("min"), md.get("max")
    if not isinstance(value, (bool, str)) and value is not None:
        if lo is not None and value < lo:
            raise ValueError(f"{path}: {value} is below the minimum {lo}")
        if hi is not None and value > hi:
            raise ValueError(f"{path}: {value} is above the maximum {hi}")
    return value


# ----------------------------------------------------------------------------
# Presets - ready-made scenarios to start experimenting from
# ----------------------------------------------------------------------------

PRESETS: dict[str, tuple[str, dict]] = {
    "ideal": ("Perfect lossless channel, no noise, no Eve. Everything should agree.",
              {"channel.channel_type": "ideal"}),
    "fiber_10km": ("10 km of fibre, 0.2 dB/km. Pure photon loss, no errors.", {}),
    "noisy_fiber_50km": ("50 km fibre with 2% bit flips and some detector dark counts.",
                         {"channel.distance_km": 50, "channel.bit_error_prob": 0.02,
                          "detector.efficiency": 0.2, "detector.dark_count_prob": 1e-4}),
    "eve_intercept_resend": ("Eve attacks every pulse. Expect ~25% QBER and the protocol to abort.",
                             {"channel.channel_type": "ideal", "eve.attack": "intercept_resend"}),
    "partial_eve": ("Eve attacks 20% of pulses: QBER ~5%, key survives but shrinks a lot.",
                    {"channel.channel_type": "ideal", "eve.attack": "intercept_resend",
                     "eve.interception_prob": 0.2}),
    "weak_coherent": ("Laser source (mu=0.1) over 5 km. A multi-photon penalty is subtracted. "
                      "Raise mu to 0.5 and watch the key vanish: without decoy states, multi-photon "
                      "pulses make the link insecure.",
                      {"source.source_type": "weak_coherent", "source.mean_photon_number": 0.1,
                       "source.num_pulses": 1_000_000, "channel.distance_km": 5,
                       "detector.efficiency": 0.5}),
    "misaligned": ("5 degree polarisation misalignment (QBER ~ sin^2(5deg) = 0.76%).",
                   {"channel.channel_type": "ideal", "channel.misalignment_deg": 5.0}),
    "free_space": ("2 km free-space link with beam divergence.",
                   {"channel.channel_type": "free_space", "channel.distance_km": 2.0}),
    "teaching_small": ("Small run (400 pulses, Cascade) with the full log, to follow every step by hand. "
                       "Security parameters are relaxed so a short key survives.",
                       {"source.num_pulses": 400, "channel.channel_type": "ideal",
                        "channel.bit_error_prob": 0.03, "estimation.sample_fraction": 0.2,
                        "estimation.min_sample": 10, "estimation.finite_size_bound": False,
                        "reconciliation.method": "cascade", "reconciliation.block_size": 400,
                        "reconciliation.verify_bits": 16, "privacy.eps_sec": 0.05,
                        "privacy.eps_cor": 0.05, "log.verbosity": "full", "seed": 3}),
}


def preset(name: str) -> SimConfig:
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Available: {', '.join(PRESETS)}")
    cfg = SimConfig()
    for k, v in PRESETS[name][1].items():
        cfg.set(k, v)
    return cfg

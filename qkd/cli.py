"""Command-line interface:  python -m qkd <run|params|presets|sweep|gui> ..."""

from __future__ import annotations

import argparse
import json
import sys

from . import registry
from .config import PRESETS, SimConfig, choices_of, preset
from .plugins import load_plugin_file
from .pipeline import run
from .steplog import StepLog
from . import sweep as sw


def _build_cfg(args) -> SimConfig:
    cfg = preset(args.preset) if getattr(args, "preset", None) else SimConfig()
    if getattr(args, "config", None):
        with open(args.config) as fh:
            cfg = SimConfig.from_dict(json.load(fh))
    for item in getattr(args, "set", None) or []:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got '{item}'")
        k, v = item.split("=", 1)
        cfg.set(k.strip(), v.strip())
    if getattr(args, "log", None):
        cfg.set("log.verbosity", args.log)
    return cfg


def cmd_run(args):
    cfg = _build_cfg(args)
    log = StepLog(cfg.log.verbosity)
    if not args.quiet:
        # stream every step the moment it finishes
        log.on_step(lambda st: print(st.render(cfg.log.verbosity), flush=True))
    res = run(cfg, log)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            fh.write(log.to_text(cfg.log.verbosity))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res.to_dict(), fh, indent=2)
    if args.save_config:
        with open(args.save_config, "w") as fh:
            fh.write(cfg.to_json())
    if args.quiet:
        for k, v in res.summary.items():
            print(f"{k}: {v}")
    if args.print_key and "secret_alice" in res.arrays:
        print("SECRET KEY:", "".join(map(str, res.arrays["secret_alice"])))
    return 0 if not res.summary["aborted"] else 2


def cmd_params(args):
    cfg = SimConfig()
    section = None
    for path, val, fld in cfg.iter_params():
        sec = path.split(".")[0] if "." in path else "global"
        if sec != section:
            section = sec
            print(f"\n[{sec}]")
        md = fld.metadata
        rng = ""
        if choices_of(md):
            rng = " choices=" + "|".join(choices_of(md))
        elif md.get("min") is not None or md.get("max") is not None:
            rng = f" range=[{md.get('min')}, {md.get('max')}]"
        unit = f" {md['unit']}" if md.get("unit") else ""
        print(f"  {path} = {val!r}{unit}{rng}\n      {md.get('help', '')}")


def cmd_plugins(args):
    for title, reg, grp in (("Protocols  (--set protocol=NAME)", registry.protocols, "proto"),
                            ("Error-correction methods  (--set reconciliation.method=NAME)",
                             registry.reconcilers, "ec")):
        print(f"\n{title}")
        for name, plugin in reg.items():
            print(f"  {name:12} {plugin.description}")
            if plugin.Options is not None:
                import dataclasses
                for f in dataclasses.fields(plugin.Options):
                    print(f"      {grp}.{name}.{f.name} = {f.default!r}")


def cmd_presets(args):
    for name, (desc, _) in PRESETS.items():
        print(f"{name:22} {desc}")


def cmd_sweep(args):
    cfg = _build_cfg(args)
    fld = cfg.get(args.param)
    cast = type(fld) if isinstance(fld, (int, float)) and not isinstance(fld, bool) else str
    values = sw.parse_values(args.values, float if cast in (int, float) else str)
    rows = sw.sweep(cfg, args.param, values, repeats=args.repeats,
                    metrics=args.metric or sw.DEFAULT_METRICS)
    cols = [args.param] + (args.metric or sw.DEFAULT_METRICS)
    print(sw.format_table(rows, cols))
    if args.csv:
        with open(args.csv, "w") as fh:
            fh.write(sw.to_csv(rows))
    if args.plot:
        sw.plot(rows, args.param, args.metric or ["qber", "key_rate_per_pulse"], args.plot)
        print(f"plot saved to {args.plot}")


def cmd_gui(args):
    from .gui.app import main as gui_main
    gui_main()


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    # plugin files must be loaded before the config choices are validated
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--plugin", action="append", default=[])
    known, argv = pre.parse_known_args(argv)
    for path in known.plugin:
        try:
            load_plugin_file(path)
        except Exception as e:
            print(f"error: cannot load plugin '{path}': {e}", file=sys.stderr)
            return 1

    ap = argparse.ArgumentParser(prog="python -m qkd", description="QKD sandbox",
                                 epilog="Load extra protocols / error-correction methods with "
                                        "--plugin FILE.py (repeatable, before or after the command) "
                                        "or $QKD_PLUGINS. See EXTENDING.md.")
    ap.add_argument("--plugin", action="append", metavar="FILE.py",
                    help="load a plugin file (protocol or error-correction method)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--preset", choices=list(PRESETS), help="start from a ready-made scenario")
        p.add_argument("--config", help="JSON config file (see --save-config)")
        p.add_argument("--set", action="append", metavar="KEY=VALUE",
                       help="override any parameter, e.g. --set channel.distance_km=50 (repeatable)")
        p.add_argument("--log", choices=["summary", "detailed", "full"], help="log verbosity")

    r = sub.add_parser("run", help="run one simulation and print the step-by-step log")
    common(r)
    r.add_argument("--quiet", action="store_true", help="print only the summary numbers")
    r.add_argument("--report", help="write the text log to this file")
    r.add_argument("--json", help="write the full log + summary as JSON")
    r.add_argument("--save-config", help="write the effective config as JSON")
    r.add_argument("--print-key", action="store_true", help="print the final secret key bits")
    r.set_defaults(fn=cmd_run)

    pr = sub.add_parser("params", help="list every parameter with range and explanation")
    pr.set_defaults(fn=cmd_params)
    pl = sub.add_parser("plugins", help="list available protocols and error-correction methods")
    pl.set_defaults(fn=cmd_plugins)
    ps = sub.add_parser("presets", help="list scenarios")
    ps.set_defaults(fn=cmd_presets)

    s = sub.add_parser("sweep", help="vary one parameter and tabulate/plot the results")
    common(s)
    s.add_argument("--param", required=True, help="parameter path, e.g. channel.distance_km")
    s.add_argument("--values", required=True, help="'start:stop:step' or 'a,b,c'")
    s.add_argument("--repeats", type=int, default=1, help="runs per value (averaged)")
    s.add_argument("--metric", action="append", help="summary metric to show (repeatable)")
    s.add_argument("--csv"); s.add_argument("--plot", help="save a PNG plot")
    s.set_defaults(fn=cmd_sweep)

    g = sub.add_parser("gui", help="open the sandbox GUI")
    g.set_defaults(fn=cmd_gui)

    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

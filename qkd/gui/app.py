"""
Sandbox GUI (PySide6).

* Parameter panels are generated automatically from qkd.config, so every parameter
  is editable, with its range, unit and explanation.
* The step log streams in live while the simulation runs in a background thread.
* Every run is kept in a history table so experiments can be compared and restored.
* The Sweep tab varies any numeric parameter and plots the effect.
"""

from __future__ import annotations

import html
import json
import sys
import traceback

from PySide6.QtCore import QObject, Qt, QThread, Signal, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter, QTabWidget, QTableWidget,
    QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget, QHeaderView)

from ..config import PRESETS, SimConfig, choices_of, coerce, preset
from ..pipeline import run
from ..steplog import LEVELS, Step, StepLog, fmt_value
from .. import sweep as sw

STATUS_COLOR = {"ok": "#2e9e5b", "warning": "#d9962b", "aborted": "#d14b4b", "skipped": "#8a8f98"}
STATUS_ICON = {"ok": "✓", "warning": "⚠", "aborted": "✗", "skipped": "–"}

SECTION_TITLES = {"global": "General", "source": "Source", "channel": "Channel", "eve": "Eve",
                  "detector": "Detector", "estimation": "QBER", "reconciliation": "Error corr.",
                  "privacy": "Privacy", "log": "Log", "ec": "EC options", "proto": "Protocol options"}


def _nice(name: str) -> str:
    words = name.split("_")
    fix = {"db": "dB", "km": "km", "cm": "cm", "urad": "µrad", "deg": "(deg)", "dv": "d_v", "dc": "d_c",
           "qber": "QBER", "eps": "ε", "ldpc": "LDPC", "ec": "EC", "f": "f", "z": "Z", "x": "X"}
    out = [fix.get(w, w) for w in words]
    out[0] = out[0][:1].upper() + out[0][1:]
    return " ".join(out)


# ---------------------------------------------------------------------------
# Step -> HTML
# ---------------------------------------------------------------------------

def step_html(st: Step, verbosity: str) -> str:
    lv = LEVELS[verbosity]
    e = html.escape
    col = STATUS_COLOR[st.status]
    out = [f'<a name="step{st.index}"></a>',
           f'<div style="margin:14px 0 4px 0;padding:6px 10px;border-left:5px solid {col};'
           f'background:rgba(128,128,128,0.12);"><span style="font-size:15px;font-weight:600;">'
           f'Step {st.index}: {e(st.title)}</span> '
           f'<span style="color:{col};font-weight:600;">{STATUS_ICON[st.status]}</span> '
           f'<span style="color:gray;font-size:11px;">&nbsp;{st.seconds * 1000:.0f} ms</span></div>',
           f'<p style="margin:4px 10px;">{e(st.what)}</p>']
    if lv >= 1 and st.params:
        out.append('<p style="margin:6px 10px 2px 10px;"><b>Parameters used</b></p><table style="margin-left:14px;">')
        out += [f'<tr><td style="color:gray;padding-right:14px;">{e(k)}</td><td>{e(fmt_value(v))}</td></tr>'
                for k, v in st.params.items()]
        out.append("</table>")
    if lv >= 1 and st.formulas:
        out.append('<p style="margin:6px 10px 2px 10px;"><b>Maths</b></p>')
        out += [f'<pre style="margin:2px 14px;">{e(f)}</pre>' for f in st.formulas]
    for l, t in st.notes:
        if LEVELS[l] <= lv:
            out.append(f'<p style="margin:6px 10px;"><i>▸ {e(t)}</i></p>')
    if st.metrics:
        out.append('<p style="margin:6px 10px 2px 10px;"><b>Results</b></p><table style="margin-left:14px;">')
        out += [f'<tr><td style="color:gray;padding-right:14px;">{e(k)}</td>'
                f'<td><b>{e(fmt_value(v))}</b></td></tr>' for k, v in st.metrics.items()]
        out.append("</table>")
    if lv >= 1 and st.data:
        out.append('<p style="margin:6px 10px 2px 10px;"><b>Data preview</b></p>')
        out.append('<pre style="margin:2px 14px;">' + "\n".join(
            f"{e(k):<22}: {e(v)}" for k, v in st.data.items()) + "</pre>")
    for title, cols, rows, level in st.tables:
        if LEVELS[level] <= lv and rows:
            out.append(f'<p style="margin:8px 10px 2px 10px;"><b>{e(title)}</b></p>'
                       '<table style="margin-left:14px;" cellpadding="3">')
            out.append("<tr>" + "".join(f'<th align="left" style="color:gray;">{e(str(c))}</th>' for c in cols) + "</tr>")
            for r in rows[:300]:
                out.append("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in r) + "</tr>")
            out.append("</table>")
            if len(rows) > 300:
                out.append(f'<p style="margin-left:14px;color:gray;">… {len(rows) - 300} more rows</p>')
    for w in st.warnings:
        out.append(f'<p style="margin:6px 10px;color:{STATUS_COLOR["aborted"] if st.status == "aborted" else STATUS_COLOR["warning"]};">'
                   f'<b>⚠ {e(w)}</b></p>')
    return "".join(out)


# ---------------------------------------------------------------------------
# Background workers
# ---------------------------------------------------------------------------

class RunWorker(QObject):
    step = Signal(object)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, cfg: SimConfig):
        super().__init__()
        self.cfg = cfg

    def go(self):
        try:
            res = run(self.cfg, StepLog(self.cfg.log.verbosity), listener=lambda s: self.step.emit(s))
            self.done.emit(res)
        except Exception:
            self.failed.emit(traceback.format_exc())


class SweepWorker(QObject):
    progress = Signal(int, int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, cfg, param, values, repeats, metrics):
        super().__init__()
        self.args = (cfg, param, values, repeats, metrics)

    def go(self):
        try:
            cfg, param, values, repeats, metrics = self.args
            rows = sw.sweep(cfg, param, values, repeats, metrics,
                            progress=lambda a, b: self.progress.emit(a, b))
            self.done.emit(rows)
        except Exception:
            self.failed.emit(traceback.format_exc())


# ---------------------------------------------------------------------------
# Parameter editor widgets
# ---------------------------------------------------------------------------

class ParamEditor(QWidget):
    """One auto-generated control for one parameter."""
    changed = Signal()
    focused = Signal(str)

    def __init__(self, path, value, fld):
        super().__init__()
        self.path, self.fld = path, fld
        md = fld.metadata
        self.default = fld.default
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        if isinstance(fld.default, bool):
            self.w = QCheckBox(); self.w.setChecked(value)
            self.w.toggled.connect(lambda _: self.changed.emit())
        elif choices_of(md):
            self.w = QComboBox(); self.w.addItems(choices_of(md)); self.w.setCurrentText(value)
            self.w.currentTextChanged.connect(lambda _: self.changed.emit())
        else:
            self.w = QLineEdit(self._fmt(value))
            self.w.editingFinished.connect(self._validate)
            self.w.setMinimumWidth(110)
        self.w.setToolTip(md.get("help", ""))
        self.w.installEventFilter(self)
        lay.addWidget(self.w)
        if md.get("unit"):
            lay.addWidget(QLabel(md["unit"]))
        lay.addStretch()

    @staticmethod
    def _fmt(v):
        if v is None:
            return ""
        if isinstance(v, float):
            return f"{v:.10g}"
        return str(v)

    def eventFilter(self, obj, ev):
        if ev.type() == ev.Type.FocusIn:
            self.focused.emit(self.path)
        return False

    def _validate(self):
        try:
            coerce(self.path, self.fld, self.w.text())
            self.w.setStyleSheet("")
            self.changed.emit()
        except ValueError as e:
            self.w.setStyleSheet("border:1px solid #d14b4b;")
            self.w.setToolTip(str(e))

    def value(self):
        if isinstance(self.w, QCheckBox):
            return self.w.isChecked()
        if isinstance(self.w, QComboBox):
            return self.w.currentText()
        return self.w.text()

    def set_value(self, v):
        self.w.blockSignals(True)
        if isinstance(self.w, QCheckBox):
            self.w.setChecked(bool(v))
        elif isinstance(self.w, QComboBox):
            self.w.setCurrentText(v)
        else:
            self.w.setText(self._fmt(v)); self.w.setStyleSheet("")
        self.w.blockSignals(False)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("QKD Sandbox – BB84 simulator")
        self.resize(1500, 920)
        self.editors: dict[str, ParamEditor] = {}
        self.steps: list[Step] = []
        self.history: list[dict] = []
        self._threads: list[QThread] = []
        self.last_result = None
        self.running = False
        self.defaults = SimConfig()

        root = QWidget(); self.setCentralWidget(root)
        v = QVBoxLayout(root)
        v.addLayout(self._build_toolbar())
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self._build_params())
        split.addWidget(self._build_right())
        split.setStretchFactor(0, 0); split.setStretchFactor(1, 1)
        split.setSizes([540, 960])
        v.addWidget(split, 1)
        self.status = QLabel("Ready. Edit any parameter, then press Run.")
        v.addWidget(self.status)
        self.debounce = QTimer(self); self.debounce.setSingleShot(True); self.debounce.setInterval(500)
        self.debounce.timeout.connect(self.run_clicked)
        self.apply_config(SimConfig())

    # ---------------------------------------------------------------- toolbar
    def _build_toolbar(self):
        h = QHBoxLayout()
        h.addWidget(QLabel("Scenario:"))
        self.preset_box = QComboBox()
        self.preset_box.addItem("(defaults)")
        for k, (desc, _) in PRESETS.items():
            self.preset_box.addItem(k)
            self.preset_box.setItemData(self.preset_box.count() - 1, desc, Qt.ToolTipRole)
        self.preset_box.activated.connect(self.preset_chosen)
        h.addWidget(self.preset_box)
        self.run_btn = QPushButton("▶  Run simulation")
        self.run_btn.setStyleSheet("font-weight:600;padding:6px 16px;")
        self.run_btn.clicked.connect(self.run_clicked)
        h.addWidget(self.run_btn)
        self.live = QCheckBox("Re-run automatically when a parameter changes")
        self.live.setToolTip("Sandbox mode: every edit re-runs the simulation (best with ≤100k pulses).")
        h.addWidget(self.live)
        h.addStretch()
        for text, fn in [("Reset", lambda: self.apply_config(SimConfig())), ("Load config…", self.load_config),
                         ("Save config…", self.save_config), ("Export log…", self.export_log)]:
            b = QPushButton(text); b.clicked.connect(fn); h.addWidget(b)
        return h

    # ------------------------------------------------------------- parameters
    def _build_params(self):
        box = QWidget(); lay = QVBoxLayout(box); lay.setContentsMargins(0, 0, 0, 0)
        tabs = QTabWidget(); tabs.setTabPosition(QTabWidget.North); tabs.setUsesScrollButtons(True)
        tabs.setStyleSheet('QTabBar::tab { padding: 5px 7px; }')
        sections: dict[str, QFormLayout] = {}
        for path, val, fld in SimConfig().iter_params():
            sec = path.split(".")[0] if "." in path else "global"
            if sec not in sections:
                page = QWidget(); fl = QFormLayout(page); fl.setLabelAlignment(Qt.AlignLeft)
                fl.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
                sc = QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(page)
                tabs.addTab(sc, SECTION_TITLES.get(sec, sec)); sections[sec] = fl
            ed = ParamEditor(path, val, fld)
            ed.changed.connect(self.param_changed); ed.focused.connect(self.show_help)
            self.editors[path] = ed
            parts = path.split(".")
            label = fld.metadata.get("label") or (f"{parts[1]}: {_nice(fld.name).lower()}" if len(parts) == 3
                                                 else _nice(fld.name))
            lab = QLabel(label); lab.setToolTip(fld.metadata.get("help", "")); lab.setWordWrap(True)
            sections[sec].addRow(lab, ed)
        lay.addWidget(tabs, 1)
        self.help = QLabel("Click a parameter to see what it does.")
        self.help.setWordWrap(True); self.help.setMinimumHeight(70)
        self.help.setStyleSheet("padding:6px;border:1px solid rgba(128,128,128,0.4);border-radius:4px;")
        lay.addWidget(self.help)
        return box

    def show_help(self, path):
        fld = self.editors[path].fld; md = fld.metadata
        extra = ""
        if choices_of(md):
            extra = f"  Options: {', '.join(choices_of(md))}."
        elif md.get("min") is not None or md.get("max") is not None:
            extra = f"  Range: {md.get('min')} … {md.get('max')}."
        self.help.setText(f"<b>{path}</b><br>{html.escape(md.get('help', ''))}{extra}")

    def param_changed(self):
        if self.live.isChecked() and not self.running:
            self.debounce.start()

    def read_config(self) -> SimConfig:
        cfg = SimConfig()
        for path, ed in self.editors.items():
            try:
                cfg.set(path, ed.value())
            except ValueError as e:
                raise ValueError(str(e))
        return cfg

    def apply_config(self, cfg: SimConfig):
        for path, val, _ in cfg.iter_params():
            self.editors[path].set_value(val)

    def preset_chosen(self, i):
        name = self.preset_box.currentText()
        self.apply_config(SimConfig() if name == "(defaults)" else preset(name))
        if name in PRESETS:
            self.status.setText(f"Scenario '{name}': {PRESETS[name][0]}")

    # ------------------------------------------------------------------ right
    def _build_right(self):
        self.tabs = QTabWidget()
        # --- log
        w = QWidget(); l = QVBoxLayout(w)
        top = QHBoxLayout()
        top.addWidget(QLabel("Detail level:"))
        self.verb = QComboBox(); self.verb.addItems(["summary", "detailed", "full"]); self.verb.setCurrentText("detailed")
        self.verb.currentTextChanged.connect(self.rerender)
        top.addWidget(self.verb); top.addStretch()
        l.addLayout(top)
        sp = QSplitter(Qt.Horizontal)
        self.step_list = QListWidget(); self.step_list.setMaximumWidth(260)
        self.step_list.currentRowChanged.connect(self.jump_to_step)
        self.browser = QTextBrowser(); self.browser.setOpenLinks(False)
        sp.addWidget(self.step_list); sp.addWidget(self.browser); sp.setStretchFactor(1, 1)
        l.addWidget(sp, 1)
        self.tabs.addTab(w, "Step-by-step log")
        # --- results
        self.results = QTextBrowser()
        self.tabs.addTab(self.results, "Results and keys")
        # --- history
        w = QWidget(); l = QVBoxLayout(w)
        l.addWidget(QLabel("Every run is recorded here. Double-click a row to restore its parameters."))
        self.hist = QTableWidget(0, 0); self.hist.verticalHeader().setVisible(False); self.hist.setEditTriggers(QTableWidget.NoEditTriggers)
        self.hist.setSelectionBehavior(QTableWidget.SelectRows)
        self.hist.cellDoubleClicked.connect(self.restore_history)
        l.addWidget(self.hist)
        self.tabs.addTab(w, "Run history")
        # --- sweep
        self.tabs.addTab(self._build_sweep(), "Parameter sweep")
        return self.tabs

    def _build_sweep(self):
        w = QWidget(); l = QVBoxLayout(w)
        g = QGridLayout()
        g.addWidget(QLabel("Parameter to vary:"), 0, 0)
        self.sw_param = QComboBox()
        for path, val, fld in SimConfig().iter_params():
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val is not None:
                self.sw_param.addItem(path)
        self.sw_param.setCurrentText("channel.distance_km")
        g.addWidget(self.sw_param, 0, 1)
        g.addWidget(QLabel("from / to / points:"), 1, 0)
        self.sw_from, self.sw_to = QLineEdit("0"), QLineEdit("100")
        self.sw_n = QSpinBox(); self.sw_n.setRange(2, 200); self.sw_n.setValue(11)
        hh = QHBoxLayout(); [hh.addWidget(x) for x in (self.sw_from, self.sw_to, self.sw_n)]
        g.addLayout(hh, 1, 1)
        g.addWidget(QLabel("runs per point:"), 2, 0)
        self.sw_rep = QSpinBox(); self.sw_rep.setRange(1, 50); self.sw_rep.setValue(1)
        g.addWidget(self.sw_rep, 2, 1)
        g.addWidget(QLabel("Plot:"), 3, 0)
        mh = QHBoxLayout(); self.sw_metrics = {}
        for m in ["qber", "sifted", "leak_bits", "final_key_length", "key_rate_per_pulse", "recon_efficiency"]:
            cb = QCheckBox(m); cb.setChecked(m in ("qber", "key_rate_per_pulse")); self.sw_metrics[m] = cb; mh.addWidget(cb)
        g.addLayout(mh, 3, 1)
        l.addLayout(g)
        tip = QLabel("Tip: set a seed (General tab) for reproducible curves, or raise 'runs per point' to average out "
                     "random noise. Parameters that the current setup ignores (e.g. distance on an 'ideal' channel) "
                     "will give a flat line.")
        tip.setWordWrap(True); tip.setStyleSheet("color:gray;"); l.addWidget(tip)
        self.sw_btn = QPushButton("Run sweep (uses the current parameters as the baseline)")
        self.sw_btn.clicked.connect(self.run_sweep)
        l.addWidget(self.sw_btn)
        self.sw_bar = QProgressBar(); l.addWidget(self.sw_bar)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        self.fig = Figure(figsize=(6, 4), dpi=100); self.canvas = FigureCanvasQTAgg(self.fig)
        l.addWidget(self.canvas, 1)
        self.sw_rows = []
        b = QPushButton("Save sweep as CSV…"); b.clicked.connect(self.save_sweep); l.addWidget(b)
        return w

    # ------------------------------------------------------------------ runs
    def _thread(self, worker):
        th = QThread(self); worker.moveToThread(th)
        th.started.connect(worker.go); self._threads.append(th)
        for sig in ("done", "failed"):
            getattr(worker, sig).connect(th.quit)
        return th

    def closeEvent(self, ev):
        for th in self._threads:
            th.quit(); th.wait(3000)
        super().closeEvent(ev)

    def run_clicked(self):
        if self.running:
            return
        try:
            cfg = self.read_config()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid parameter", str(e)); return
        self.running = True
        self.run_btn.setEnabled(False); self.run_btn.setText("Running…")
        self.steps = []; self.step_list.clear(); self.browser.clear(); self._html = ""
        self.cfg_running = cfg
        self.verb.blockSignals(True); self.verb.setCurrentText(cfg.log.verbosity); self.verb.blockSignals(False)
        self.worker = RunWorker(cfg)
        self.worker.step.connect(self.on_step, Qt.QueuedConnection)
        self.worker.done.connect(self.on_done, Qt.QueuedConnection)
        self.worker.failed.connect(self.on_fail, Qt.QueuedConnection)
        self.tabs.setCurrentIndex(0)
        self._thread(self.worker).start()

    def on_step(self, st: Step):
        self.steps.append(st)
        it = QListWidgetItem(f"{STATUS_ICON[st.status]}  {st.index}. {st.title}")
        self.step_list.addItem(it)
        self.browser.append(step_html(st, self.verb.currentText()))
        self.status.setText(f"Step {st.index}: {st.title}")

    def finish_run(self):
        self.running = False
        self.run_btn.setEnabled(True); self.run_btn.setText("▶  Run simulation")

    def on_fail(self, tb):
        self.finish_run()
        QMessageBox.critical(self, "Simulation error", tb)

    def on_done(self, res):
        self.finish_run()
        self.last_result = res
        s = res.summary
        self.status.setText("Aborted: " + s["abort_reason"] if s["aborted"] else
                            f"Done. Secret key: {s['final_key_length']} bits "
                            f"({s['key_rate_per_pulse']:.4g} per pulse) in {s['runtime_s']:.2f} s.")
        self.show_results(res)
        self.add_history(res)

    def rerender(self):
        v = self.verb.currentText()
        self.browser.setHtml("".join(step_html(s, v) for s in self.steps))

    def jump_to_step(self, row):
        if row >= 0:
            self.browser.scrollToAnchor(f"step{row + 1}")

    def show_results(self, res):
        s = res.summary; A = res.arrays
        def row(k, v): return f"<tr><td style='color:gray;padding-right:16px;'>{html.escape(k)}</td><td><b>{html.escape(fmt_value(v))}</b></td></tr>"
        pairs = [("Pulses sent", s["pulses"]), ("Detected", s.get("clicks")), ("Sifted", s.get("sifted")),
                 ("QBER (measured)", s.get("qber")), ("QBER (theory)", s.get("qber_expected")),
                 ("QBER upper bound", s.get("qber_upper")), ("Reconciled bits", s.get("reconciled")),
                 ("Leaked in reconciliation", s.get("leak_bits")), ("Efficiency f", s.get("recon_efficiency")),
                 ("Final secret key (bits)", s["final_key_length"]), ("Secret bits per pulse", s["key_rate_per_pulse"]),
                 ("Keys identical", s["keys_match"]), ("Aborted", s["aborted"]), ("Run time (s)", s["runtime_s"])]
        h = ["<h3>Summary</h3><table>" + "".join(row(k, v) for k, v in pairs if v is not None) + "</table>"]
        if s["aborted"]:
            h.append(f"<p style='color:{STATUS_COLOR['aborted']};'><b>Aborted: {html.escape(s['abort_reason'])}</b></p>")
        if "secret_alice" in A:
            ka = "".join(map(str, A["secret_alice"][:512])); kb = "".join(map(str, A["secret_bob"][:512]))
            more = " …" if len(A["secret_alice"]) > 512 else ""
            h.append(f"<h3>Final secret key (first 512 bits)</h3><p><b>Alice</b></p><pre style='white-space:pre-wrap;'>{ka}{more}</pre>"
                     f"<p><b>Bob</b></p><pre style='white-space:pre-wrap;'>{kb}{more}</pre>")
        self.results.setHtml("".join(h))

    # --------------------------------------------------------------- history
    HIST_COLS = ["#", "pulses", "distance", "bit err", "Eve", "QBER", "sifted", "leaked", "key bits", "key/pulse", "status"]

    def add_history(self, res):
        c, s = res.config, res.summary
        status = "aborted" if s["aborted"] else ("no key" if s["final_key_length"] == 0 else "key")
        self.history.append(dict(cfg=c.copy(), vals=[len(self.history) + 1, c.source.num_pulses, c.channel.distance_km,
                                                     c.channel.bit_error_prob, c.eve.attack, s.get("qber"), s.get("sifted"),
                                                     s.get("leak_bits"), s["final_key_length"], s["key_rate_per_pulse"], status]))
        self.hist.setColumnCount(len(self.HIST_COLS)); self.hist.setHorizontalHeaderLabels(self.HIST_COLS)
        self.hist.setRowCount(len(self.history))
        for r, h in enumerate(self.history):
            for ci, v in enumerate(h["vals"]):
                self.hist.setItem(r, ci, QTableWidgetItem(fmt_value(v) if v is not None else "-"))
        self.hist.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.hist.scrollToBottom()

    def restore_history(self, row, _col):
        self.apply_config(self.history[row]["cfg"]); self.status.setText(f"Restored parameters of run #{row + 1}.")

    # ----------------------------------------------------------------- sweep
    def run_sweep(self):
        try:
            cfg = self.read_config()
            lo, hi, n = float(self.sw_from.text()), float(self.sw_to.text()), self.sw_n.value()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid input", str(e)); return
        import numpy as np
        param = self.sw_param.currentText()
        vals = list(np.linspace(lo, hi, n))
        if isinstance(cfg.get(param), int):
            vals = sorted(set(int(round(v)) for v in vals))
        metrics = [m for m, cb in self.sw_metrics.items() if cb.isChecked()] or ["qber"]
        self.sw_metrics_used = metrics; self.sw_param_used = param
        self.sw_btn.setEnabled(False); self.sw_bar.setMaximum(len(vals)); self.sw_bar.setValue(0)
        self.swworker = SweepWorker(cfg, param, vals, self.sw_rep.value(), sw.DEFAULT_METRICS)
        self.swworker.progress.connect(lambda a, b: self.sw_bar.setValue(a), Qt.QueuedConnection)
        self.swworker.done.connect(self.sweep_done, Qt.QueuedConnection)
        self.swworker.failed.connect(lambda tb: (self.sw_btn.setEnabled(True), QMessageBox.critical(self, "Sweep error", tb)),
                                     Qt.QueuedConnection)
        self._thread(self.swworker).start()

    def sweep_done(self, rows):
        self.sw_btn.setEnabled(True); self.sw_rows = rows
        self.fig.clear()
        ms = self.sw_metrics_used; p = self.sw_param_used
        n = len(ms)
        x = [r[p] for r in rows]
        axes = self.fig.subplots(n, 1, sharex=True, squeeze=False)[:, 0]
        for ax, m in zip(axes, ms):
            ax.plot(x, [r[m] for r in rows], marker="o")
            ax.set_ylabel(m); ax.grid(alpha=0.3)
            if f"{m}_std" in rows[0]:
                import numpy as np
                y = np.array([r[m] for r in rows]); s = np.array([r[f"{m}_std"] for r in rows])
                ax.fill_between(x, y - s, y + s, alpha=0.2)
        axes[-1].set_xlabel(p)
        self.fig.tight_layout(); self.canvas.draw()
        self.status.setText(f"Sweep of {p} finished ({len(rows)} points).")

    def save_sweep(self):
        if not self.sw_rows:
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Save sweep", "sweep.csv", "CSV (*.csv)")
        if fn:
            with open(fn, "w") as fh:
                fh.write(sw.to_csv(self.sw_rows))

    # ----------------------------------------------------------------- files
    def save_config(self):
        try:
            cfg = self.read_config()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid parameter", str(e)); return
        fn, _ = QFileDialog.getSaveFileName(self, "Save configuration", "config.json", "JSON (*.json)")
        if fn:
            with open(fn, "w") as fh:
                fh.write(cfg.to_json())

    def load_config(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Load configuration", "", "JSON (*.json)")
        if fn:
            try:
                with open(fn) as fh:
                    self.apply_config(SimConfig.from_dict(json.load(fh)))
            except Exception as e:
                QMessageBox.warning(self, "Could not load", str(e))

    def export_log(self):
        if not self.steps:
            QMessageBox.information(self, "Nothing to export", "Run a simulation first."); return
        fn, _ = QFileDialog.getSaveFileName(self, "Export log", "qkd_log.txt", "Text (*.txt);;JSON (*.json);;HTML (*.html)")
        if not fn:
            return
        v = self.verb.currentText()
        with open(fn, "w", encoding="utf-8") as fh:
            if fn.endswith(".json"):
                json.dump(self.last_result.to_dict(), fh, indent=2)
            elif fn.endswith(".html"):
                fh.write("<html><body style='font-family:sans-serif'>" + "".join(step_html(s, v) for s in self.steps) + "</body></html>")
            else:
                fh.write("\n".join(s.render(v) for s in self.steps))


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    f = app.font(); f.setPointSize(10); app.setFont(f)
    w = MainWindow(); w.show()
    if QApplication.instance() is app and not app.property("embedded"):
        sys.exit(app.exec())
    return w


if __name__ == "__main__":
    main()

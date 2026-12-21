import numpy as np
from qkd import preset, run, StepLog
from qkd.sweep import sweep, parse_values


def test_listener_receives_steps_live_in_order():
    seen = []
    c = preset("ideal"); c.set("source.num_pulses", 2000)
    run(c, listener=lambda s: seen.append(s.key))
    assert seen == ["config", "alice", "source", "eve", "channel", "bob", "sifting", "estimation",
                    "reconciliation", "privacy", "summary"]


def test_verbosity_levels_show_more_detail():
    c = preset("teaching_small")
    r = run(c)
    s, d, f = (len(r.report(v)) for v in ("summary", "detailed", "full"))
    assert s < d < f
    assert "Trace of the first" in r.report("full") and "Trace of the first" not in r.report("detailed")


def test_sweep_monotonic_and_parse():
    assert parse_values("0:20:10") == [0.0, 10.0, 20.0] and parse_values("a,b", str) == ["a", "b"]
    c = preset("fiber_10km"); c.set("source.num_pulses", 20000); c.set("seed", 1)
    rows = sweep(c, "channel.distance_km", [0, 20, 60], metrics=["sifted"])
    s = [r["sifted"] for r in rows]
    assert s[0] > s[1] > s[2]


def test_gui_builds_and_runs(qtbot=None):
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QTimer, QEventLoop
    app = QApplication.instance() or QApplication([])
    from qkd.gui.app import MainWindow
    w = MainWindow()
    assert len(w.editors) == len(list(preset("ideal").iter_params()))
    w.editors["source.num_pulses"].w.setText("3000")
    w.run_clicked()
    loop = QEventLoop(); t = QTimer(); t.timeout.connect(lambda: loop.quit() if not w.running else None)
    t.start(50); QTimer.singleShot(30000, loop.quit); loop.exec(); t.stop()
    assert len(w.steps) == 11 and w.last_result is not None
    w.close()

"""Review F1: the runtime fails loudly instead of dying silently.

* a window that raises is logged, counted and skipped; ten in a row stop the
  loop and set ``failed``;
* a trigger or mining callback that raises never stops detection;
* the watchdog health check reports a dead, failed or stalled loop and a lost
  audio stream;
* mining writes run on their own thread, and a write failure disables mining
  without touching detection.
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from sed.config import Config, ProjectLayout
from sed.runtime.health import RuntimeHealth
from sed.runtime.infer import RealtimeInference, RuntimeDetection
from sed.runtime.mining import BackgroundMiner, DetectionMiner
from sed.runtime.smooth import TriggerEvent


def _bare_runtime(**overrides) -> RealtimeInference:
    """A RealtimeInference with just the state the supervision paths touch."""
    rt = RealtimeInference.__new__(RealtimeInference)
    rt.max_consecutive_errors = 10
    rt.failed = None
    rt._consecutive_errors = 0
    rt._stop = threading.Event()
    rt._thread = None
    rt.stats = {
        "loop_heartbeat": None,
        "loop_errors": 0,
        "output_errors": 0,
        "last_loop_error": None,
        "last_window_ts": None,
    }
    for key, value in overrides.items():
        setattr(rt, key, value)
    return rt


def test_one_failing_window_is_skipped_and_scoring_continues():
    rt = _bare_runtime()
    calls = []

    def process(_waves, *, trigger):
        calls.append(trigger)
        if len(calls) == 3:
            raise RuntimeError("backend hiccup")

    rt._process_window = process
    for _ in range(6):
        rt._process_window_supervised([np.zeros(4)], trigger=True)

    assert len(calls) == 6
    assert rt.stats["loop_errors"] == 1
    assert rt.stats["last_loop_error"] == "RuntimeError: backend hiccup"
    assert rt._consecutive_errors == 0
    assert rt.failed is None
    assert rt.stats["last_window_ts"] is not None


def test_ten_consecutive_failures_mark_the_loop_failed():
    rt = _bare_runtime()

    def process(_waves, *, trigger):
        raise ValueError("feature extractor broke")

    rt._process_window = process
    for _ in range(9):
        rt._process_window_supervised([np.zeros(4)], trigger=True)
    assert rt.failed is None
    rt._process_window_supervised([np.zeros(4)], trigger=True)
    assert rt.failed is not None
    assert "10 consecutive windows failed" in rt.failed
    assert "feature extractor broke" in rt.failed


class _FakeRing:
    def __init__(self):
        self._idx = 0

    @property
    def write_idx(self) -> int:
        # Audio keeps arriving: one hop of new samples per read.
        self._idx += 10
        return self._idx


def test_real_loop_thread_stops_itself_after_repeated_failures():
    rt = _bare_runtime(
        onset_gating=False,
        live_monitor=True,
        hop_input_n=10,
        window_input_n=10,
        capture=SimpleNamespace(ring=_FakeRing()),
    )
    rt._read_channel_window = lambda start: [np.zeros(10, dtype=np.float32)]

    def process(_waves, *, trigger):
        raise RuntimeError("always broken")

    rt._process_window = process
    rt._thread = threading.Thread(target=rt._loop, daemon=True)
    rt._thread.start()
    rt._thread.join(timeout=5.0)

    assert not rt._thread.is_alive()
    assert rt.failed is not None
    assert rt.stats["loop_errors"] == 10
    assert rt.stats["loop_heartbeat"] is not None


def test_a_crash_outside_window_scoring_is_recorded():
    rt = _bare_runtime()

    def boom():
        raise KeyError("ring")

    rt._run_loop = boom
    rt._loop()
    assert rt.failed is not None and "KeyError" in rt.failed


class _OneShotArbiter:
    def __init__(self, cls: str):
        self.cls = cls
        self.last_smoothed: dict[str, float] = {}

    def step(self, probs):
        self.last_smoothed = dict(probs)
        return TriggerEvent(class_name=self.cls, confidence=probs[self.cls], timestamp=1.0)


def test_failing_mining_callback_does_not_block_the_trigger():
    fired: list[TriggerEvent] = []

    def bad_mining(_det):
        raise OSError(30, "Read-only file system")

    rt = _bare_runtime(
        classes=["_negative", "cheers"],
        active_channels=[0],
        arbiter=_OneShotArbiter("cheers"),
        detection_classes=set(),
        active_trigger_classes={"cheers"},
        record_sample_rate=48000,
        _mining_last_ts={},
        _on_frame=None,
        _on_detection=bad_mining,
        _on_trigger=fired.append,
        cfg=Config(),
    )
    rt.stats.update({
        "frames": 0, "triggers": 0, "per_mic_triggers": {0: 0},
        "mined_saved": 0, "mic_status": {},
    })

    rt._decide_and_fire(
        {"_negative": 0.01, "cheers": 0.99},
        np.array([[0.01, 0.99]]),
        np.zeros((480, 1), dtype=np.float32),
        -20.0, -40.0, None,
    )

    assert len(fired) == 1 and fired[0].class_name == "cheers"
    assert fired[0].mined_path is None
    assert rt.stats["output_errors"] == 1
    assert rt.stats["triggers"] == 1


def test_failing_trigger_output_is_counted_not_raised():
    def bad_output(_ev):
        raise ConnectionError("zmq down")

    rt = _bare_runtime()
    assert rt._call_output("trigger", bad_output, object()) is None
    assert rt.stats["output_errors"] == 1


# ---- health check -----------------------------------------------------------


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _health_runtime(clock: _Clock, *, alive: bool = True):
    thread = SimpleNamespace(is_alive=lambda: alive)
    capture = SimpleNamespace(state="running", last_error="", stats={"blocks": 0})
    return SimpleNamespace(
        failed=None,
        _thread=thread,
        capture=capture,
        stats={"loop_heartbeat": clock.t},
    )


def test_health_passes_while_loop_beats_and_audio_flows():
    clock = _Clock()
    rt = _health_runtime(clock)
    health = RuntimeHealth(rt, clock=clock)
    for _ in range(20):
        clock.t += 1.0
        rt.stats["loop_heartbeat"] = clock.t
        rt.capture.stats["blocks"] += 47
        assert health.check() is None


def test_health_fails_when_thread_is_dead_or_loop_gave_up():
    clock = _Clock()
    assert "not running" in RuntimeHealth(_health_runtime(clock, alive=False), clock=clock).check()
    rt = _health_runtime(clock)
    rt.failed = "10 consecutive windows failed"
    assert "gave up" in RuntimeHealth(rt, clock=clock).check()


def test_health_fails_on_a_stalled_loop():
    clock = _Clock()
    rt = _health_runtime(clock)
    health = RuntimeHealth(rt, clock=clock, loop_stall_s=5.0)
    clock.t += 6.0
    rt.capture.stats["blocks"] += 100
    assert "stalled" in health.check()


def test_health_fails_when_a_running_stream_delivers_nothing():
    clock = _Clock()
    rt = _health_runtime(clock)
    health = RuntimeHealth(rt, clock=clock, audio_stall_s=5.0)
    clock.t += 3.0
    rt.stats["loop_heartbeat"] = clock.t
    assert health.check() is None
    clock.t += 3.0
    rt.stats["loop_heartbeat"] = clock.t
    assert "delivered no audio" in health.check()


def test_health_gives_a_reconnecting_device_a_grace_period_then_fails():
    clock = _Clock()
    rt = _health_runtime(clock)
    health = RuntimeHealth(rt, clock=clock, reconnect_grace_s=30.0)
    rt.capture.state = "reconnecting"
    rt.capture.last_error = "PortAudioError: device unavailable"
    for _ in range(30):
        clock.t += 1.0
        rt.stats["loop_heartbeat"] = clock.t
        assert health.check() is None
    clock.t += 1.5
    rt.stats["loop_heartbeat"] = clock.t
    reason = health.check()
    assert reason is not None and "reconnecting" in reason and "device unavailable" in reason


def test_health_recovers_when_the_device_comes_back_in_time():
    clock = _Clock()
    rt = _health_runtime(clock)
    health = RuntimeHealth(rt, clock=clock, reconnect_grace_s=30.0, audio_stall_s=5.0)
    rt.capture.state = "reconnecting"
    clock.t += 20.0
    rt.stats["loop_heartbeat"] = clock.t
    assert health.check() is None
    rt.capture.state = "running"
    for _ in range(10):
        clock.t += 1.0
        rt.stats["loop_heartbeat"] = clock.t
        rt.capture.stats["blocks"] += 47
        assert health.check() is None


# ---- background mining ------------------------------------------------------


def _detection(cls: str = "cheers_loud") -> RuntimeDetection:
    return RuntimeDetection(
        class_name=cls,
        confidence=0.9,
        timestamp=1.0,
        kind="trigger",
        probs={cls: 0.9},
        smoothed={cls: 0.9},
        audio=np.zeros((3200, 1), dtype="float32"),
        sample_rate=32000,
        active_channels=[0],
        best_channel=0,
        peak_dbfs=-12.0,
        rms_dbfs=-30.0,
        min_dbfs=None,
        active_targets=[cls],
    )


@pytest.fixture
def mining_env(tmp_path, monkeypatch):
    from sed import config as cfg_mod
    from sed.data import library as lib_mod

    monkeypatch.setattr(cfg_mod, "PROJECTS_DIR", tmp_path)
    monkeypatch.setattr(cfg_mod, "LIBRARY_DIR", tmp_path / "data_library")
    monkeypatch.setattr(lib_mod, "LIBRARY_DIR", tmp_path / "data_library")
    ProjectLayout("p").create()
    cfg = Config()
    cfg.model.classes = ["_negative", "cheers_loud"]
    return tmp_path, cfg


def test_background_miner_writes_clips_off_the_calling_thread(mining_env):
    _tmp, cfg = mining_env
    miner = BackgroundMiner(DetectionMiner(cfg=cfg, project_id="p", classes={"cheers_loud"}))
    path = miner.submit(_detection())
    assert path is not None
    miner.flush(timeout=10.0)
    miner.close()
    assert path.exists()
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["label"] == "cheers_loud"
    assert miner.submit(_detection("_negative")) is None  # class not mined


def test_background_miner_disables_itself_after_a_write_failure(mining_env):
    _tmp, cfg = mining_env
    inner = DetectionMiner(cfg=cfg, project_id="p", classes={"cheers_loud"})

    def read_only(*_args, **_kwargs):
        raise OSError(30, "Read-only file system")

    inner.write = read_only
    miner = BackgroundMiner(inner)
    t0 = time.monotonic()
    assert miner.submit(_detection()) is not None  # queued; the caller never blocks
    assert time.monotonic() - t0 < 0.5
    miner.flush(timeout=10.0)
    assert miner.disabled_reason is not None and "Read-only" in miner.disabled_reason
    assert miner.submit(_detection()) is None
    miner.close()

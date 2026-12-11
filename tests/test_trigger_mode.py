"""Review F8: the default decision mode must be able to fire on a short event."""

from __future__ import annotations

import pytest

from sed.config import Config, InferenceCfg
from sed.runtime.scoring import build_arbiter


def test_onset_gating_is_the_default():
    cfg = Config()
    assert cfg.inference.onset_gating_enabled is True
    assert cfg.inference.trigger_mode_problem() is None


def test_sliding_with_smoothing_is_reported_but_still_loads():
    # Older bundles froze onset_gating_enabled = false with smoothing on; they
    # must still load (the edge config decides the mode at runtime).
    inf = InferenceCfg(onset_gating_enabled=False, smoothing_enabled=True)
    problem = inf.trigger_mode_problem()
    assert problem is not None
    assert "onset_gating_enabled = true" in problem


def test_sliding_without_smoothing_is_allowed():
    inf = InferenceCfg(onset_gating_enabled=False, smoothing_enabled=False)
    assert inf.trigger_mode_problem() is None


def test_runtime_refuses_sliding_with_smoothing():
    from sed.runtime.infer import RealtimeInference

    cfg = Config()
    cfg.inference.onset_gating_enabled = False
    cfg.inference.smoothing_enabled = True
    with pytest.raises(ValueError, match="refusing to start inference"):
        RealtimeInference(cfg, "p")


def test_run_refuses_before_opening_audio(monkeypatch):
    from sed.runtime import run as run_mod

    cfg = Config()
    cfg.inference.onset_gating_enabled = False
    monkeypatch.setattr(run_mod, "load_config_for_inference", lambda _pid: cfg)

    def _no_runtime(*_a, **_k):
        raise AssertionError("runtime must not be built")

    monkeypatch.setattr(run_mod, "RealtimeInference", _no_runtime)
    with pytest.raises(SystemExit, match="refusing to start inference"):
        run_mod.run("p", with_artnet=False, verbose_level="none")


def _events_for_one_perfect_window(cfg: Config) -> int:
    arbiter = build_arbiter(cfg, list(cfg.model.classes))
    t0 = 10.0  # past the arbiter's start-up refractory
    events = [arbiter.step({"_negative": 0.0, "clink": 1.0}, now=t0)]
    for i in range(1, 8):
        events.append(arbiter.step({"_negative": 1.0, "clink": 0.0}, now=t0 + 0.3 * i))
    return sum(1 for e in events if e is not None)


def test_default_arbiter_fires_once_on_one_perfect_window():
    cfg = Config.model_validate({"dataset": {"target_classes": ["_negative", "clink"]}})
    assert _events_for_one_perfect_window(cfg) == 1


def test_sliding_with_smoothing_never_fires_on_one_perfect_window():
    cfg = Config.model_validate({
        "dataset": {"target_classes": ["_negative", "clink"]},
        "inference": {"onset_gating_enabled": False, "smoothing_enabled": True},
    })
    assert _events_for_one_perfect_window(cfg) == 0

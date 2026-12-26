"""The live decision when every window is classified, with no onset detection.

Review F8 still holds: settings that cannot catch a short event are refused.
"""

from __future__ import annotations

import pytest

from sed.config import Config
from sed.runtime.scoring import build_arbiter

HOP_S = 0.05
LOUD = 0.97


def _cfg(classes=("_negative", "glass_a", "glass_b"), inference=None, **sections) -> Config:
    """A config in continuous mode, unless `inference` says otherwise."""
    return Config.model_validate({
        "dataset": {"target_classes": list(classes)},
        "features": {"window_seconds": 0.4},
        "inference": {"onset_gating_enabled": False, **(inference or {})},
        **sections,
    })


def _run(cfg: Config, windows: list[dict[str, float]]) -> list[tuple[str, int]]:
    """Feed windows one hop apart; return (class, window number) per trigger."""
    arbiter = build_arbiter(cfg, list(cfg.model.classes))
    fired = []
    for i, probs in enumerate(windows):
        for ev in arbiter.step_all(probs, now=10.0 + i * HOP_S):
            fired.append((ev.class_name, i))
    return fired


QUIET = {"_negative": 0.05}
A = {"_negative": 0.02, "glass_a": LOUD}
B = {"_negative": 0.02, "glass_b": LOUD}


# ---- settings ---------------------------------------------------------------


def test_onset_is_the_default_and_continuous_works_with_the_default_step():
    cfg = Config()
    assert cfg.inference.onset_gating_enabled is True
    assert cfg.inference.hop_ms == 50
    assert cfg.trigger_mode_problem() is None
    cfg.inference.onset_gating_enabled = False
    assert cfg.trigger_mode_problem() is None


def test_a_step_too_long_for_a_short_sound_is_reported_but_still_loads():
    # Older configs carry hop_ms = 300; they must still load.
    cfg = _cfg(inference={"hop_ms": 300})
    problem = cfg.trigger_mode_problem()
    assert problem is not None
    assert "hop_ms = 300 is too long" in problem
    assert "Set hop_ms to 66 or less" in problem
    cfg.inference.hop_ms = 66
    assert cfg.trigger_mode_problem() is None


def test_onset_gating_has_no_step_limit():
    cfg = _cfg(inference={"hop_ms": 300, "onset_gating_enabled": True})
    assert cfg.trigger_mode_problem() is None
    assert cfg.trigger_mode_warning() is None


def test_independent_targets_need_a_score_per_class():
    cfg = _cfg(inference={"independent_targets": True}, training={"loss": "cross_entropy"})
    assert "independent_targets" in cfg.trigger_mode_problem()
    cfg.training.loss = "bce_logits"
    assert cfg.trigger_mode_problem() is None


def test_a_model_trained_at_one_position_is_warned_about():
    assert "crop_jitter_ms = 0" in _cfg().trigger_mode_warning()
    assert _cfg(training={"crop_jitter_ms": 50}).trigger_mode_warning() is None


def test_runtime_refuses_a_step_that_can_miss_a_sound():
    from sed.runtime.infer import RealtimeInference

    with pytest.raises(ValueError, match="refusing to start inference"):
        RealtimeInference(_cfg(inference={"hop_ms": 300}), "p")


def test_run_refuses_before_opening_audio(monkeypatch):
    from sed.runtime import run as run_mod

    cfg = _cfg(inference={"hop_ms": 300})
    monkeypatch.setattr(run_mod, "load_config_for_inference", lambda _pid: cfg)

    def _no_runtime(*_a, **_k):
        raise AssertionError("runtime must not be built")

    monkeypatch.setattr(run_mod, "RealtimeInference", _no_runtime)
    with pytest.raises(SystemExit, match="refusing to start inference"):
        run_mod.run("p", with_artnet=False, verbose_level="none")


# ---- decisions --------------------------------------------------------------


def test_one_clink_in_many_windows_fires_once():
    assert _run(_cfg(), [QUIET] * 3 + [A] * 6 + [QUIET] * 6) == [("glass_a", 5)]


def test_a_dip_in_the_middle_of_a_ring_does_not_fire_again():
    windows = [A] * 4 + [QUIET] * 2 + [A] * 30
    assert _run(_cfg(), windows) == [("glass_a", 2)]


def test_one_or_two_high_windows_are_not_enough():
    assert _run(_cfg(), [QUIET, A, QUIET, A, A, QUIET]) == []


def test_the_same_glass_fires_again_after_it_has_left():
    windows = [A] * 6 + [QUIET] * 6 + [A] * 6
    assert _run(_cfg(), windows) == [("glass_a", 2), ("glass_a", 14)]


def test_another_glass_right_after_is_delayed_not_lost():
    # Struck 0.3 s after the first: its windows start at 6. The first trigger
    # was at window 2, so the wait of one 0.4 s window ends at window 10.
    windows = [A] * 6 + [B] * 6 + [QUIET] * 6
    assert _run(_cfg(), windows) == [("glass_a", 2), ("glass_b", 10)]


def test_two_glasses_at_once():
    both = {"_negative": 0.02, "glass_a": 0.96, "glass_b": 0.95}
    # One winner per window: too close to call, so neither fires.
    assert _run(_cfg(), [both] * 6) == []
    cfg = _cfg(inference={"independent_targets": True}, training={"loss": "bce_logits"})
    assert _run(cfg, [both] * 6) == [("glass_a", 2), ("glass_b", 2)]


@pytest.mark.parametrize("independent", [False, True])
def test_vetoes_and_suppressors_block_every_window(independent):
    cfg = _cfg(
        classes=("_negative", "glass_a", "hardnegs"),
        inference={"independent_targets": independent},
        training={"loss": "bce_logits"},
    )
    vetoed = {"_negative": 0.6, "glass_a": LOUD}
    outvoted = {"_negative": 0.02, "glass_a": 0.92, "hardnegs": 0.99}
    assert _run(cfg, [vetoed] * 6) == []
    assert _run(cfg, [outvoted] * 6) == []
    assert _run(cfg, [{"_negative": 0.02, "glass_a": LOUD}] * 6) == [("glass_a", 2)]


def test_a_dropout_forgets_the_current_sound():
    cfg = _cfg()
    arbiter = build_arbiter(cfg, list(cfg.model.classes))
    for i in range(2):
        assert arbiter.step_all(A, now=10.0 + i * HOP_S) == []
    arbiter.reset()
    assert arbiter.step_all(A, now=10.2) == []


def test_onset_gating_still_decides_on_a_single_window():
    cfg = _cfg(inference={"onset_gating_enabled": True})
    assert _run(cfg, [A] + [QUIET] * 6) == [("glass_a", 0)]

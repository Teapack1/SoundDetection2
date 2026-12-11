"""Review F12: a trigger's ArtNet value is a scene code, sent as a step."""

from __future__ import annotations

import threading

import pytest

from sed.config import ArtnetCfg, Config
from sed.lighting.artnet import ArtnetController, Cue, channel_values


def _emitted(cues: list[Cue], *, fps: int = 30, seconds: float = 3.0) -> dict[int, set[int]]:
    seen: dict[int, set[int]] = {}
    for i in range(int(seconds * fps) + 1):
        for ch, v in channel_values(cues, i / fps).items():
            if v:
                seen.setdefault(ch, set()).add(v)
    return seen


@pytest.mark.parametrize("value", [1, 2, 3, 85, 170, 255])
def test_step_cue_emits_only_its_value(value):
    seen = _emitted([Cue(channel=1, start_ts=0.0, peak=value, hold_ms=600)])
    assert seen == {1: {value}}


def test_step_cue_returns_to_zero_after_hold():
    cue = Cue(channel=1, start_ts=0.0, peak=170, hold_ms=600)
    assert cue.value(0.0) == 170
    assert cue.value(0.599) == 170
    assert cue.value(0.6) == 0
    assert cue.is_done(0.6)
    assert not cue.is_done(0.5)


def test_fade_cue_is_opt_in_and_passes_through_lower_values():
    seen = _emitted([Cue(channel=1, start_ts=0.0, peak=255, mode="fade")])
    assert 255 in seen[1]
    assert len(seen[1]) > 10  # the ramp crosses many other codes


def _controller(cfg: Config) -> ArtnetController:
    ctl = object.__new__(ArtnetController)
    ctl.cfg = cfg
    ctl._cues = []
    ctl._lock = threading.Lock()
    return ctl


def test_fire_class_uses_target_value_and_mode():
    cfg = Config.model_validate({
        "dataset": {"target_classes": ["_negative", "wine", "champagne", "beer"]},
        "artnet": {"hold_ms": 500},
        "targets": {
            "wine": {"channel": 1, "value": 85},
            "champagne": {"channel": 1, "value": 255},
            "beer": {"channel": 2, "value": 40, "artnet_mode": "fade"},
            "_negative": {"enabled": False},
        },
    })
    ctl = _controller(cfg)

    assert ctl.fire_class("wine") is True
    assert ctl.fire_class("beer") is True
    assert ctl.fire_class("_negative") is False
    assert ctl.fire_class("unknown") is False

    by_channel = {c.channel: c for c in ctl._cues}
    assert by_channel[1].peak == 85
    assert by_channel[1].mode == "step"
    assert by_channel[1].hold_ms == 500
    assert by_channel[2].mode == "fade"


def test_new_cue_replaces_the_running_cue_on_its_channel():
    cfg = Config.model_validate({
        "dataset": {"target_classes": ["_negative", "wine", "champagne"]},
        "targets": {
            "wine": {"channel": 1, "value": 85},
            "champagne": {"channel": 1, "value": 255},
        },
    })
    ctl = _controller(cfg)

    ctl.fire_class("champagne")
    ctl.fire_class("wine")

    assert [(c.channel, c.peak) for c in ctl._cues] == [(1, 85)]


def test_hold_must_cover_two_frames():
    with pytest.raises(ValueError, match="hold_ms"):
        ArtnetCfg(fps=30, hold_ms=40)
    assert ArtnetCfg(fps=30, hold_ms=67).hold_ms == 67


def test_artnet_mode_defaults_to_step():
    cfg = Config.model_validate({
        "dataset": {"target_classes": ["_negative", "wine"]},
        "targets": {"wine": {"channel": 1, "value": 85}},
    })
    assert cfg.targets["wine"].artnet_mode == "step"

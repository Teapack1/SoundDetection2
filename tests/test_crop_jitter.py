"""Training-only onset jitter uses available real context and preserves labels."""

import json
import random

import numpy as np
import pytest
import soundfile as sf

from sed.config import Config
from sed.data.training_window import load_training_window
from sed.train.datamodule import SedDataset

SR = 32000


def _clip(tmp_path, meta, *, seconds=1.0):
    p = tmp_path / "event.wav"
    x = np.linspace(-0.2, 0.2, round(seconds * SR), dtype=np.float32)
    sf.write(p, x, SR, subtype="FLOAT")
    p.with_suffix(".json").write_text(json.dumps(meta))
    return p, x


def _dataset(p, *, train, jitter=None, frame=False):
    cfg = Config.model_validate({"dataset": {"target_classes": ["_negative", "glass"]}})
    cfg.model.sample_rate = SR
    cfg.features.window_seconds = 0.4
    cfg.onset.preroll_ms = 120
    cfg.model.task = "frame" if frame else "clip"
    if jitter is not None:
        cfg.training.crop_jitter_ms = jitter
    return SedDataset(
        p.parent / "rows.csv",
        ["_negative", "glass"],
        cfg,
        train=train,
        rows=[{"path": str(p), "class_name": "glass"}],
    )


def test_training_draws_vary_reproducibly_and_eval_stays_fixed(tmp_path):
    p, samples = _clip(tmp_path, {"onset_offset_s": 0.5})
    train = _dataset(p, train=True, jitter=40)
    val = _dataset(p, train=False, jitter=40)
    default = _dataset(p, train=True)
    state = random.getstate()
    try:
        random.seed(41)
        draws = [train._load(str(p)) for _ in range(10)]
        random.seed(41)
        offsets = [offset for _, offset in draws]
        assert len(set(offsets)) > 1
        assert offsets == [train._load(str(p))[1] for _ in draws]
        for wave, offset in draws:
            assert 0.34 <= offset <= 0.42
            start = round(offset * SR)
            np.testing.assert_array_equal(wave, samples[start : start + round(0.4 * SR)])
        for dataset in (default, val):
            assert [dataset._load(str(p))[1] for _ in draws] == [0.38] * len(draws)
    finally:
        random.setstate(state)


@pytest.mark.parametrize("side, expected", [("left", 0.36), ("right", 0.42)])
def test_confirmed_pair_stays_complete_and_frame_targets_follow_crop(
    tmp_path, monkeypatch, side, expected
):
    intervals = [
        {"label": "glass", "confirmed": True, "onset_s": start, "offset_s": stop}
        for start, stop in [(0.5, 0.54), (0.72, 0.76)]
    ]
    p, _ = _clip(tmp_path, {"event_intervals": intervals})
    train = _dataset(p, train=True, jitter=40, frame=True)
    monkeypatch.setattr(random, "randint", lambda lo, hi: lo if side == "left" else hi)
    assert train._load(str(p))[1] == pytest.approx(expected)
    _, targets = train[0]
    frames = targets.shape[-1]
    wanted = np.zeros(frames)
    for row in intervals:
        lo = round((row["onset_s"] - expected) / 0.4 * frames)
        hi = round((row["offset_s"] - expected) / 0.4 * frames)
        wanted[lo:hi] = 1
    np.testing.assert_array_equal(targets[1].numpy(), wanted)


@pytest.mark.parametrize(
    "onset, lower, upper",
    [(0.01, 0, 0), (0.1, 0, 0.02), (0.75, 0.59, 0.6), (0.97, 0.6, 0.6)],
)
def test_edges_respect_recording_bounds(tmp_path, monkeypatch, onset, lower, upper):
    p, _ = _clip(tmp_path, {"onset_offset_s": onset})
    for choose, expected in ((min, lower), (max, upper)):
        monkeypatch.setattr(random, "randint", choose)
        _, start = load_training_window(p, SR, 0.4, 0.12, crop_jitter_ms=40)
        assert start == pytest.approx(expected)
        assert start <= onset < start + 0.4


@pytest.mark.parametrize("seconds", [0.4, 0.6])
def test_no_extra_padding_for_short_or_equal_recordings(tmp_path, seconds):
    p, _ = _clip(tmp_path, {"onset_offset_s": 0.1}, seconds=seconds)
    baseline, _ = load_training_window(p, SR, 0.6, 0.12)
    actual, start = load_training_window(p, SR, 0.6, 0.12, crop_jitter_ms=100)
    np.testing.assert_array_equal(actual, baseline)
    assert start == 0


def test_large_jitter_keeps_room_for_decay_after_unannotated_onset(tmp_path, monkeypatch):
    p, _ = _clip(tmp_path, {"onset_offset_s": 0.5})
    monkeypatch.setattr(random, "randint", min)
    _, earliest = load_training_window(p, SR, 0.4, 0.12, crop_jitter_ms=500)
    assert earliest == 0.3
    monkeypatch.setattr(random, "randint", max)
    _, latest = load_training_window(p, SR, 0.4, 0.12, crop_jitter_ms=500)
    assert latest == 0.5


def test_unfit_confirmed_span_keeps_baseline_crop(tmp_path):
    intervals = [{"label": "glass", "confirmed": True, "onset_s": 0.25, "offset_s": 0.8}]
    p, _ = _clip(tmp_path, {"event_intervals": intervals})
    _, start = load_training_window(p, SR, 0.4, 0.12, crop_jitter_ms=40)
    assert start == 0.13


def test_negative_jitter_is_invalid():
    with pytest.raises(ValueError, match="crop_jitter_ms"):
        Config.model_validate({"training": {"crop_jitter_ms": -1}})

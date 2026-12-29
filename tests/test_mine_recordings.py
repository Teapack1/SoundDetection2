"""Mining false calls from long recordings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sed import config as config_mod
from sed.audio.features import build_feature_extractor
from sed.config import Config, ProjectLayout
from sed.data.library import PENDING_REVIEW_STATUS, Library, LibraryClip
from sed.data.splits import split_group_key
from sed.data.training_window import load_training_window
from sed.runtime import mine_recordings as mine
from sed.runtime.mine_recordings import (
    MiningCancelled,
    MiningSettings,
    SkipList,
    mine_recordings,
    scan_recording,
)

RATE = 32000
CLASSES = ["_negative", "cheers"]


def _recording(path, seconds, hits, *, channels=1, rate=RATE):
    """Quiet noise with short tone bursts: ``hits`` is (time, frequency, level)."""
    rng = np.random.default_rng(len(hits) + int(seconds))
    audio = rng.normal(0, 1e-4, (round(seconds * rate), channels)).astype(np.float32)
    t = np.arange(round(0.05 * rate)) / rate
    for at, freq, level, *ch in hits:
        i = round(at * rate)
        audio[i:i + len(t), ch[0] if ch else 0] += level * np.sin(2 * np.pi * freq * t)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, rate, subtype="PCM_16")
    return path


def _peak_score(waves, rate):
    """Stands in for a model: the louder the peak near the lead-in, the surer."""
    rows = []
    for wave in waves:
        env = np.abs(wave)
        at = int(env.argmax()) / rate
        p = float(env.max()) * (1.0 - min(abs(at - 0.12), 0.2))
        rows.append([1.0 - p, p])
    return np.array(rows)


def _scan(path, settings=None, **kwargs):
    return scan_recording(
        path, "abc", _peak_score, classes=CLASSES, targets=["cheers"],
        window_s=0.4, settings=settings or MiningSettings(), **kwargs,
    )


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project whose model is `_peak_score`."""
    monkeypatch.setattr(config_mod, "LIBRARY_DIR", tmp_path / "library")
    monkeypatch.setattr(config_mod, "PROJECTS_DIR", tmp_path / "projects")
    cfg = Config()
    cfg.model.sample_rate = RATE
    cfg.model.classes = list(CLASSES)
    cfg.dataset.target_classes = list(CLASSES)
    cfg.features.window_seconds = 0.4
    cfg.deploy.active_model = "m1"

    mel = build_feature_extractor(cfg)

    class Scorer:
        def __init__(self, cfg, model_dir):
            pass

        def features(self, waves, rate):
            return np.stack([np.asarray(mel(np.array(w)))[0] for w in waves])[:, None]

        __call__ = staticmethod(_peak_score)

    monkeypatch.setattr(mine, "load_config_for_inference_model", lambda *_: cfg)
    monkeypatch.setattr(mine, "_ModelScorer", Scorer)
    layout = ProjectLayout("bar")
    layout.dataset_dir.mkdir(parents=True)
    return cfg, layout


def test_scan_finds_each_sound_once_and_crosses_block_borders(tmp_path):
    hits = [(5.0, 3000, 0.9), (29.95, 3000, 0.8), (30.2, 3000, 0.4), (61.0, 3000, 0.7)]
    scan = _scan(_recording(tmp_path / "bar.wav", 70, hits))
    found = sorted(c.start_s + 0.12 for c in scan.calls)
    # 29.95 and 30.2 are one sound: the stronger one stays.
    assert found == pytest.approx([5.0, 29.95, 61.0], abs=0.06)
    assert scan.scored_s == pytest.approx(70, abs=0.5)


def test_scan_keeps_the_microphone_that_heard_it_best(tmp_path):
    path = _recording(
        tmp_path / "two.wav", 6, [(2.0, 3000, 0.5, 0), (2.01, 3000, 0.9, 1)], channels=2)
    (call,) = _scan(path).calls
    assert call.channel == 1


def test_scan_never_scores_a_skipped_part(tmp_path):
    path = _recording(tmp_path / "bar.wav", 20, [(5.0, 3000, 0.9), (15.0, 3000, 0.9)])
    scan = _scan(path, skip=[(4.0, 5.0), (4.9, 6.0)])
    assert [c.start_s + 0.12 for c in scan.calls] == pytest.approx([15.0], abs=0.06)
    assert scan.scored_s < 18


def test_scan_can_be_cancelled(tmp_path):
    path = _recording(tmp_path / "bar.wav", 5, [])
    with pytest.raises(MiningCancelled):
        _scan(path, cancelled=lambda: True)


def test_skip_list_matches_names_paths_and_copies(tmp_path):
    csv_path = tmp_path / "mining_skip.csv"
    csv_path.write_text(
        "file,start_s,end_s,sha256,reason\n"
        "rio*.wav,,,,reserved for a test\n"
        ",,,abc123,copy of rio\n"
        "session.wav,10,12,,clink\n"
        "session.wav,60,,,test part\n",
        encoding="utf-8",
    )
    skip = SkipList.load(csv_path)
    assert skip.spans(tmp_path / "rio-2.wav", "x") == ("reserved for a test", [])
    assert skip.spans(tmp_path / "other.wav", "abc123")[0] == "copy of rio"
    assert skip.spans(tmp_path / "session.wav", "x") == (None, [(10, 12), (60, np.inf)])
    assert skip.spans(tmp_path / "free.wav", "x") == (None, [])


@pytest.mark.parametrize("row", [
    {"file": "", "sha256": ""},
    {"file": "a.wav", "start_s": "ten"},
    {"file": "a.wav", "start_s": "5", "end_s": "4"},
])
def test_a_broken_skip_list_stops_the_scan(row):
    with pytest.raises(ValueError, match="line 2"):
        SkipList([row])


def test_mined_clips_wait_for_review_and_train_on_the_scored_window(project, tmp_path):
    cfg, _ = project
    path = _recording(tmp_path / "rec" / "bar.wav", 20, [(0.02, 2000, 0.6), (8.0, 3000, 0.9)])
    result = mine_recordings("bar", [path.parent])
    assert len(result.saved) == 2

    recording, rate = sf.read(str(path), dtype="float32")
    for call, wav in zip(result.selected, result.saved, strict=True):
        clip = LibraryClip.from_sidecar(wav, Library().root)
        assert clip.review_status == PENDING_REVIEW_STATUS
        assert clip.category == "mined"
        window, _offset = load_training_window(wav, RATE, 0.4, cfg.window_lead_in_s())
        start = round(call.start_s * rate)
        scored = recording[start:start + len(window)]
        assert np.abs(window - scored).max() < 1e-3


def test_clips_of_one_recording_share_a_split_group(project, tmp_path):
    path = _recording(tmp_path / "bar_0001.wav", 20, [(4.0, 2000, 0.6), (8.0, 3000, 0.9)])
    result = mine_recordings("bar", [path])
    clips = [LibraryClip.from_sidecar(w, Library().root) for w in result.saved]
    assert len(clips) == 2
    assert len({split_group_key(clip) for clip in clips}) == 1


def test_a_second_scan_brings_only_new_sounds(project, tmp_path):
    path = _recording(tmp_path / "bar.wav", 20, [(4.0, 2000, 0.6), (8.0, 3000, 0.9)])
    assert len(mine_recordings("bar", [path]).saved) == 2
    again = mine_recordings("bar", [path])
    assert again.saved == []
    assert again.left_out["mined before"] == 2


def test_a_dry_run_writes_nothing(project, tmp_path):
    path = _recording(tmp_path / "bar.wav", 10, [(4.0, 2000, 0.6)])
    result = mine_recordings("bar", [path], write=False)
    assert len(result.selected) == 1
    assert not list((tmp_path / "library").rglob("*.wav"))
    assert not (tmp_path / "library" / "mined").exists()


def test_test_validation_reserved_and_copied_recordings_are_refused(project, tmp_path):
    _, layout = project
    rec = tmp_path / "rec"
    held = _recording(rec / "held.wav", 5, [(2.0, 3000, 0.9)])
    clip = _recording(tmp_path / "clips" / "c.wav", 1, [(0.2, 3000, 0.9)])
    clip.with_suffix(".json").write_text(json.dumps({"source_path": str(held)}))
    (layout.dataset_dir / "test.csv").write_text(f"path,class_name\n{clip},cheers\n")
    _recording(rec / "rio.wav", 5, [(3.0, 3000, 0.9)])
    first = _recording(rec / "a.wav", 6, [(3.0, 3000, 0.9)])
    (rec / "b.wav").write_bytes(first.read_bytes())
    (rec / "broken.wav").write_bytes(b"not audio")
    _recording(rec / "short.wav", 0.2, [])
    Library()
    (tmp_path / "library" / "mining_skip.csv").write_text("file,reason\nrio.wav,reserved\n")

    result = mine_recordings("bar", [rec])
    refused = {p.name: why for p, why in result.refused}
    assert set(refused) == {"held.wav", "rio.wav", "b.wav", "broken.wav", "short.wav"}
    assert "test" in refused["held.wav"]
    assert [r.path.name for r in result.recordings] == ["a.wav"]


def test_one_recording_and_one_kind_cannot_fill_the_set(project, tmp_path):
    same = [(2.0 + 2 * i, 3000, 0.9 - i / 100) for i in range(8)]
    varied = [(20.0 + 2 * i, 500 + 700 * i, 0.5) for i in range(4)]
    path = _recording(tmp_path / "bar.wav", 40, same + varied)
    kinds = mine_recordings("bar", [path], settings=MiningSettings(per_kind=2), write=False)
    assert kinds.left_out["too many that look alike"] >= 5
    assert sum(c.start_s > 19 for c in kinds.selected) >= 3
    few = mine_recordings("bar", [path], settings=MiningSettings(per_recording=3), write=False)
    assert len(few.selected) == 3


def test_the_scorer_pads_the_last_batch(monkeypatch, tmp_path):
    """The compiled model takes a fixed batch; padding must not add rows."""
    from sed.runtime import backends

    seen = []

    class Backend:
        def infer(self, batch):
            seen.append(batch.shape[0])
            return np.zeros((batch.shape[0], 2), dtype=np.float32)

    monkeypatch.setattr(backends, "build_inference_backend", lambda *a, **k: Backend())
    cfg = Config()
    cfg.model.classes = list(CLASSES)
    cfg.features.window_seconds = 0.4
    scorer = mine._ModelScorer(cfg, tmp_path)
    waves = [np.zeros(round(0.4 * 48000), dtype=np.float32)] * 40
    assert scorer(waves, 48000).shape == (40, 2)
    assert seen == [32, 32]


def test_a_kind_is_compared_with_all_its_clips():
    """0, 20 and 40 degrees apart: the last is unlike the first but like the second."""
    calls = [mine.Call(Path("a.wav"), str(i), 0, 0.0, "cheers", 0.9 - i / 10, {}) for i in range(3)]
    scan = mine.RecordingScan(Path("a.wav"), "a", 1.0, 1.0, calls)
    angles = {str(i): np.deg2rad(20 * i) for i in range(3)}

    def look(call):
        angle = angles[call.recording_id]
        return np.array([np.cos(angle), np.sin(angle)])

    chosen, left_out = mine.select_calls(
        [scan], MiningSettings(per_kind=2, kind_similarity=0.9), look=look)
    assert [c.recording_id for c in chosen] == ["0", "1"]
    assert left_out["too many that look alike"] == 1

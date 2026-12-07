"""Regression tests for the review fixes: suppressor-aware metrics, selection
score, mixup presence labels, ASL, onset framing of derived clips, triggering
channel selection, legacy corpus leakage, split seed and val_fraction."""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf
import torch

CLASSES = ["_negative", "cheers", "hardnegs"]
ROLES = {"_negative": "negative", "cheers": "target", "hardnegs": "suppressor"}


# --- B: suppressor-aware sweep and checkpoint counts ------------------------


def test_sweep_treats_suppressor_wins_as_abstain_and_targets_only_in_recall():
    from sed.train.operating_point import sweep

    probs = np.array([[0.01, 0.99, 0.01], [0.01, 0.02, 0.99], [0.99, 0.01, 0.01]])
    targets = np.eye(3)[[1, 2, 0]]
    point = sweep(probs, targets, CLASSES, negative_max=0.5, margin=0.08,
                  grid=[0.9], roles=ROLES)["points"][0]

    assert point["recall_macro"] == 1.0
    assert set(point["recall_per_class"]) == {"cheers"}
    assert point["n_false"] == 0


def test_sweep_counts_a_target_firing_on_a_hardneg_clip():
    from sed.train.operating_point import sweep

    probs = np.array([[0.01, 0.99, 0.01], [0.01, 0.97, 0.02], [0.99, 0.01, 0.01]])
    targets = np.eye(3)[[1, 2, 0]]
    curve = sweep(probs, targets, CLASSES, negative_max=0.5, margin=0.08,
                  grid=[0.9], roles=ROLES)

    assert curve["n_negatives"] == 2
    assert curve["points"][0]["n_false"] == 1


def test_default_grid_reaches_zero_false_fires():
    from sed.train.operating_point import sweep

    probs = np.array([[0.0, 0.999, 0.0], [0.0, 0.998, 0.0], [0.9, 0.0, 0.0]])
    targets = np.eye(3)[[1, 0, 0]]
    curve = sweep(probs, targets, CLASSES, negative_max=0.95, margin=0.0, roles=ROLES)

    assert any(p["n_false"] == 0 and p["recall_macro"] == 1.0 for p in curve["points"])


def test_checkpoint_counts_include_suppressor_clips_as_false_alarm_opportunities():
    from sed.train.lit_module import (
        fixed_threshold_trigger_counts,
        summarize_fixed_threshold_counts,
    )

    probs = torch.tensor([[0.01, 0.99, 0.01], [0.01, 0.97, 0.02], [0.99, 0.01, 0.01]])
    targets = torch.eye(3)[[1, 2, 0]]
    mask = torch.tensor([False, True, False])
    counts = fixed_threshold_trigger_counts(
        probs, targets, negative_indices=[0], threshold=0.9, negative_max=0.5,
        margin_to_second_best=0.08, firing_mask=mask,
    )
    recall, fp = summarize_fixed_threshold_counts(*counts, negative_indices=[0], firing_mask=mask)

    assert int(counts[3]) == 2          # the _negative AND the hardnegs clip
    assert int(counts[2]) == 1          # cheers fired on the hardnegs clip
    assert float(recall) == 1.0
    assert float(fp) == pytest.approx(500.0)


# --- selection score ---------------------------------------------------------


def test_resolvable_band_floors_at_one_false_fire():
    from sed.train.operating_point import resolvable_band

    assert resolvable_band(500) == (2.0, 20.0)
    lo, hi = resolvable_band(20)
    assert lo == pytest.approx(50.0) and hi == pytest.approx(500.0)


def test_selection_score_rewards_separation_and_needs_both_sides():
    from sed.train.operating_point import selection_score, sweep

    rng = np.random.default_rng(0)
    n_pos, n_neg = 50, 200
    targets = np.eye(3)[[1] * n_pos + [0] * n_neg]

    def curve(pos_score, neg_score):
        probs = np.zeros((n_pos + n_neg, 3))
        probs[:n_pos, 1] = pos_score
        probs[n_pos:, 1] = neg_score
        probs[n_pos:, 0] = 0.2
        return sweep(probs, targets, CLASSES, negative_max=0.5, margin=0.0, roles=ROLES)

    good = selection_score(curve(rng.uniform(0.9, 1.0, n_pos), rng.uniform(0.0, 0.5, n_neg)))
    bad = selection_score(curve(rng.uniform(0.0, 1.0, n_pos), rng.uniform(0.0, 1.0, n_neg)))
    assert good == pytest.approx(1.0)
    assert bad < 0.5
    only_targets = sweep(np.eye(3)[[1, 1]], np.eye(3)[[1, 1]], CLASSES,
                         negative_max=0.5, margin=0.0, roles=ROLES)
    assert selection_score(only_targets) is None


# --- mixup presence labels -----------------------------------------------------


def test_mixup_marks_presence_and_clears_negative_when_an_event_is_mixed_in(monkeypatch):
    from sed.train import lit_module

    class FixedBeta:
        def __init__(self, *_a):
            pass

        def sample(self):
            return torch.tensor(0.6)

    monkeypatch.setattr(torch.distributions, "Beta", FixedBeta)
    monkeypatch.setattr(torch, "randperm", lambda n, device=None: torch.tensor([1, 0]))
    x = torch.zeros(2, 1, 4, 4)
    y = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])   # cheers, _negative
    _x, y_mix = lit_module.mixup_batch(x, y, 0.3, negative_indices=[0])

    assert y_mix.tolist() == [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]


def test_mixup_ignores_a_component_below_the_label_floor(monkeypatch):
    from sed.train import lit_module

    class FixedBeta:
        def __init__(self, *_a):
            pass

        def sample(self):
            return torch.tensor(0.95)

    monkeypatch.setattr(torch.distributions, "Beta", FixedBeta)
    monkeypatch.setattr(torch, "randperm", lambda n, device=None: torch.tensor([1, 0]))
    y = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # _negative, cheers
    _x, y_mix = lit_module.mixup_batch(torch.zeros(2, 1, 2, 2), y, 0.3, negative_indices=[0])

    # Row 0 is 95 % background + 5 % clink: the clink is effectively absent.
    assert y_mix[0].tolist() == [1.0, 0.0, 0.0]
    assert y_mix[1].tolist() == [0.0, 1.0, 0.0]


# --- ASL -------------------------------------------------------------------------


def test_asymmetric_loss_focuses_by_target_polarity():
    from sed.train.model import AsymmetricLoss

    loss = AsymmetricLoss(gamma_pos=1.0, gamma_neg=2.0, clip=0.05)
    logits = torch.zeros(1, 2)                      # p = 0.5 everywhere
    targets = torch.tensor([[1.0, 0.0]])
    pos = -(0.5 ** 1.0) * np.log(0.5)
    neg = -(0.45 ** 2.0) * np.log(0.55)
    assert float(loss(logits, targets)) == pytest.approx((pos + neg) / 2, rel=1e-5)


def test_asymmetric_loss_clip_zeroes_easy_negatives():
    from sed.train.model import AsymmetricLoss

    p = 0.04
    logit = float(np.log(p / (1 - p)))
    assert float(AsymmetricLoss(clip=0.05)(torch.tensor([[logit]]), torch.tensor([[0.0]]))) == 0.0


# --- C: onset framing --------------------------------------------------------------


def _clink(sr: int, n: int, onset: int, rng) -> np.ndarray:
    x = 0.003 * rng.standard_normal(n).astype(np.float32)
    t = np.arange(n - onset) / sr
    x[onset:] += (0.05 * np.sin(2 * np.pi * 3500 * t) * np.exp(-t / 0.08)).astype(np.float32)
    return x


def test_transient_locator_returns_the_onset_not_the_window_start():
    from sed.data import augment

    augment.set_augment_features(None)
    sr = 32000
    rng = np.random.default_rng(1)
    for onset_s in (0.2, 0.45, 0.7):
        onset = int(onset_s * sr)
        frame = augment._locate_transient_frame(_clink(sr, sr, onset, rng), sr)
        assert abs(augment._frame_to_sample(frame, sr) - onset) <= int(0.02 * sr)


def test_derived_provenance_inherits_the_recorded_onset(tmp_path):
    from sed.data.augment import _derived_provenance

    src = tmp_path / "base.wav"
    sf.write(str(src), np.zeros(32000, dtype=np.float32), 32000)
    src.with_suffix(".json").write_text(json.dumps({"onset_offset_s": 0.31, "session_id": "s1"}))

    assert _derived_provenance(src, "overlay")["onset_offset_s"] == pytest.approx(0.31)


def test_training_window_places_the_sidecar_onset_at_the_lead_in(tmp_path):
    from sed.data.training_window import load_training_window

    sr = 32000
    wav = tmp_path / "clip.wav"
    wave = np.zeros(sr, dtype=np.float32)
    wave[int(0.6 * sr)] = 0.9
    sf.write(str(wav), wave, sr)
    wav.with_suffix(".json").write_text(json.dumps({"onset_offset_s": 0.6}))

    window, offset = load_training_window(wav, sr, 0.4, 0.12)
    assert offset == pytest.approx(0.48, abs=1e-3)
    assert int(np.argmax(np.abs(window))) == pytest.approx(int(0.12 * sr), abs=2)


# --- D: triggering channel --------------------------------------------------------


def test_primary_column_follows_the_triggering_microphone():
    from sed.data.training_window import primary_audio_column

    meta = {"recorded_channels": [0, 1, 2], "triggered_channels": [2]}
    assert primary_audio_column(meta, 3) == 2
    mined = {"active_channels": [0, 1, 2], "best_channel": 1}
    assert primary_audio_column(mined, 3) == 1
    loudest = {"recorded_channels": [0, 3], "triggered_channels": [0, 3],
               "triggered_peak_dbfs": {"0": -30.0, "3": -12.0}}
    assert primary_audio_column(loudest, 2) == 1
    assert primary_audio_column({}, 3) == 0


def test_default_rule_trains_on_triggered_split_channels_only():
    from sed.data.compose import _default_channel_choice
    from sed.data.library import LibraryClip

    parent = LibraryClip(uuid="P", relpath="p.wav", label="x", clip_kind="multichannel",
                         recorded_channels=[0, 1, 2], triggered_channels=[2])
    child_fired = LibraryClip(uuid="C2", relpath="c2.wav", label="x", clip_kind="channel_split",
                              parent_uuid="P", recorded_channels=[2])
    child_quiet = LibraryClip(uuid="C0", relpath="c0.wav", label="x", clip_kind="channel_split",
                              parent_uuid="P", recorded_channels=[0])
    parents = {"P": parent}

    assert not _default_channel_choice(parent, parents)
    assert _default_channel_choice(child_fired, parents)
    assert not _default_channel_choice(child_quiet, parents)
    unsplit = LibraryClip(uuid="U", relpath="u.wav", label="x", clip_kind="multichannel")
    assert _default_channel_choice(unsplit, parents)


# --- G: legacy augmented corpus clips ---------------------------------------------


def _corpus_row(rel: str, cls: str = "cheers") -> dict:
    from sed import config as config_mod

    return {"path": str(config_mod.LIBRARY_DIR / "pretraining" / rel), "class_name": cls,
            "origin": "pretraining", "session_id": rel.split("/")[1]}


def test_legacy_augmented_clips_never_enter_val_and_follow_their_session():
    from sed.data.splits import split_pool_rows_detailed

    rows = []
    for s in range(6):
        rows += [_corpus_row(f"cheers/sess{s}/c{s}_{i:04d}.wav") for i in range(10)]
        rows += [_corpus_row(f"_cheers/_sess{s}/aug{s}_{i:04d}.wav") for i in range(10)]
    train, val, diag = split_pool_rows_detailed(rows, val_frac=0.34, seed=1)

    assert val and all("/_cheers/" not in r["path"] for r in val)
    held_out = {r["path"].split("/")[-2] for r in val}
    for r in train:
        if "/_cheers/" in r["path"]:
            assert r["path"].split("/")[-2].lstrip("_") not in held_out
    assert diag["legacy_derived"] == 60


def test_legacy_augmented_clips_without_a_raw_version_stay_raw():
    from sed.data.splits import split_pool_rows_detailed

    rows = [_corpus_row(f"_klatsch/_s{s}/k{s}_{i:04d}.wav", "hardnegs")
            for s in range(4) for i in range(5)]
    _train, val, diag = split_pool_rows_detailed(rows, val_frac=0.25, seed=1)

    assert val and diag["legacy_derived"] == 0


# --- split seed + val_fraction ------------------------------------------------------


def _write_pool(tmp_path, n_groups=8):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    rows = []
    for g in range(n_groups):
        for cls in ("_negative", "cheers"):
            for i in range(4):
                wav = tmp_path / f"{cls}_{g}_{i}.wav"
                sf.write(str(wav), np.zeros(3200, dtype=np.float32), 32000)
                rows.append({"path": str(wav), "class_name": cls, "session_id": f"{cls}{g}",
                             "split_group": f"{cls}{g}", "origin": "sounds"})
    with open(dataset / "train.csv", "w", encoding="utf-8") as f:
        f.write("path,class_name,session_id,split_group,origin\n")
        for r in rows:
            f.write(f"{r['path']},{r['class_name']},{r['session_id']},{r['split_group']},{r['origin']}\n")
    (dataset / "test.csv").write_text("path,class_name\n")
    (dataset / "classes.json").write_text(json.dumps({"classes": ["_negative", "cheers"]}))
    return dataset


def _dm(tmp_path, dataset, updates):
    from sed.config import Config
    from sed.train.datamodule import SedDataModule

    cfg = Config()
    cfg.model.classes = ["_negative", "cheers"]
    cfg.features.window_seconds = 0.1
    for (block, key), value in updates.items():
        setattr(getattr(cfg, block), key, value)
    dm = SedDataModule(cfg, project_id="t", dataset_dir=dataset)
    dm.setup()
    return dm


def test_val_split_ignores_the_training_seed(tmp_path):
    dataset = _write_pool(tmp_path)
    a = _dm(tmp_path, dataset, {("training", "seed"): 1})
    b = _dm(tmp_path, dataset, {("training", "seed"): 2})
    c = _dm(tmp_path, dataset, {("dataset", "split_seed"): 7})

    paths = lambda dm: sorted(r["path"] for r in dm.val_ds.rows)  # noqa: E731
    assert paths(a) == paths(b)
    assert paths(a) != paths(c)


def test_val_fraction_zero_means_no_validation(tmp_path):
    dataset = _write_pool(tmp_path)
    dm = _dm(tmp_path, dataset, {("dataset", "val_fraction"): 0.0})

    assert len(dm.val_ds) == 0 and len(dm.train_ds) == 64


# --- PCEN ---------------------------------------------------------------------------


def test_pcen_keeps_contrast_for_a_quiet_high_band_transient():
    from sed.audio.features import waveform_to_feature

    sr = 32000
    rng = np.random.default_rng(0)
    x = (0.001 * rng.standard_normal(int(0.4 * sr))).astype(np.float32)
    t = np.arange(int(0.2 * sr)) / sr
    x[4000:4000 + len(t)] += (0.003 * np.sin(2 * np.pi * 9000 * t) * np.exp(-t / 0.05)).astype(np.float32)
    feature = waveform_to_feature(x, sr, feature_type="mel", compression="pcen", fmax=15000)

    assert float(feature[95:115].max() - np.median(feature[95:115])) > 2.0

"""PyTorch Lightning DataModule for SED training.

Reads the CSVs produced by ``sed dataset compose`` and computes log-mel
spectrograms with the configured feature extractor. Offline augmentation
produces ordinary WAV rows. Optional crop jitter and SpecAugment apply
only when drawing examples for training.

``train.csv`` is the whole train+val pool (no val.csv is composed): ``setup``
splits it into train/val live, on the fly, seeded by ``cfg.dataset.split_seed``
(independent of the training seed) — an ordinary part of the training
procedure, not a project-level artifact.
Only the frozen test set (``test.csv``) is built ahead of time, in the
Library tab.

Class balancing is model-agnostic and configured once through
``training.class_balance``. ``sqrt`` moderately tempers label imbalance;
``balanced`` assigns half of the probability mass to ``_negative`` (when
present) and splits the other half uniformly across target classes. Both modes
temper recording groups within each class by their square-root size. Losses are
left unweighted so the correction is applied exactly once.
"""

from __future__ import annotations

import csv
import json
import logging
import math
from collections import defaultdict
from pathlib import Path

import lightning as lightning
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from sed.audio.features import build_feature_extractor, window_sample_count
from sed.config import Config, ProjectLayout
from sed.data.training_window import (
    confirmed_intervals,
    load_clip_wave,
    load_training_window,
    read_sidecar,
    scan_starts,
)
from sed.train.objective import is_single_label_loss

log = logging.getLogger(__name__)

def _uses_class_balancing(cfg: Config) -> bool:
    """Whether this supervised run uses the unified balanced sampler."""
    return (
        str(cfg.training.pretraining_objective) == "supervised"
        and str(cfg.training.class_balance) != "off"
    )


def _sampling_group_key(row: dict, row_index: int) -> str:
    """Stable recording-group key for hierarchical training sampling.

    New composed rows carry ``split_group``. Older datasets fall back to their
    session, then full path; a row-local key is the last resort so missing
    provenance cannot accidentally collapse unrelated clips into one group.
    Prefixes keep values from different provenance fields unambiguous.
    """
    # New provenance pins derived variants to their original recording. It is
    # stronger than a legacy split_group and mirrors split_group_key(), so the
    # sampler cannot reward one source merely because it has many augmentation
    # families.
    source_split_group = str(row.get("source_split_group") or "").strip()
    if source_split_group:
        return f"group:{source_split_group}"
    split_group = str(row.get("split_group") or "").strip()
    if split_group:
        return f"group:{split_group}"
    session_id = str(row.get("session_id") or "").strip()
    if session_id:
        return f"session:{session_id}"
    path = str(row.get("path") or "").strip()
    if path:
        return f"path:{path}"
    return f"row:{row_index}"


def _class_balance_weights(
    rows: list[dict],
    mode: str,
    *,
    negative_classes: set[str] | None = None,
) -> torch.Tensor:
    """Return normalized per-row probabilities for one balance mode.

    ``sqrt`` uses square-root-tempered mass at the background/target and target
    class levels. ``balanced`` gives background and targets 50% each, then
    divides target mass uniformly. In both modes, a recording group's mass is
    proportional to ``sqrt(size)`` and clips are uniform inside the group.

    ``negative_classes`` (default ``{"_negative"}``) is the full set of
    background/role="negative" classes — when more than one is present (e.g.
    `_negative` split alongside a curated `hardneg` bucket), their combined
    row count is what gets the 50%/sqrt-tempered background mass, individually
    reweighted by size so a small bucket isn't oversampled relative to a large
    one.
    """
    if not rows:
        return torch.empty(0, dtype=torch.double)
    if mode not in {"sqrt", "balanced"}:
        raise ValueError(f"unsupported class-balance mode: {mode!r}")
    negative_classes = {"_negative"} if negative_classes is None else set(negative_classes)

    by_class: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_class[str(row.get("class_name") or "")].append(index)

    class_names = sorted(by_class)
    present_negative_classes = [name for name in class_names if name in negative_classes]
    target_classes = [name for name in class_names if name not in negative_classes]
    if present_negative_classes and target_classes:
        negative_sizes = {name: len(by_class[name]) for name in present_negative_classes}
        negative_size = sum(negative_sizes.values())
        if mode == "balanced":
            negative_mass = 0.5
            target_mass = 0.5
            target_weights = {name: 1.0 for name in target_classes}
        else:
            target_size = sum(len(by_class[name]) for name in target_classes)
            root_denominator = math.sqrt(negative_size) + math.sqrt(target_size)
            negative_mass = math.sqrt(negative_size) / root_denominator
            target_mass = math.sqrt(target_size) / root_denominator
            target_weights = {
                name: math.sqrt(len(by_class[name])) for name in target_classes
            }
        negative_weights = {
            name: math.sqrt(size) for name, size in negative_sizes.items()
        }
        negative_denominator = sum(negative_weights.values())
        target_denominator = sum(target_weights.values())
        class_mass = {
            name: negative_mass * negative_weights[name] / negative_denominator
            for name in present_negative_classes
        }
        class_mass.update({
            name: target_mass * target_weights[name] / target_denominator
            for name in target_classes
        })
    else:
        class_weights = {
            name: (math.sqrt(len(by_class[name])) if mode == "sqrt" else 1.0)
            for name in class_names
        }
        class_denominator = sum(class_weights.values())
        class_mass = {
            name: class_weights[name] / class_denominator for name in class_names
        }

    weights = torch.zeros(len(rows), dtype=torch.double)
    for class_name in class_names:
        groups: dict[str, list[int]] = defaultdict(list)
        for index in by_class[class_name]:
            groups[_sampling_group_key(rows[index], index)].append(index)
        group_denominator = sum(math.sqrt(len(indices)) for indices in groups.values())
        for indices in groups.values():
            # group mass is proportional to sqrt(n); division by n makes clip
            # selection uniform inside that group.
            per_clip = class_mass[class_name] / (
                group_denominator * math.sqrt(len(indices))
            )
            weights[indices] = per_clip
    return weights


def _specaugment_fill(cfg: Config) -> float | torch.Tensor:
    """Feature-domain fill for SpecAugment masks — scalar or ``(F, 1)`` tensor.

    Masking means "no energy here", which is 0.0 in the compressed domain. What
    that becomes at the model's input depends only on the normalization stage,
    so the fill is that stage applied to 0.0: z-score → ``(0 − mean)/std`` (a
    per-band vector when fitted per band), min-max → ``clip((0 − lo)/(hi − lo))``,
    none → plain 0.0. The EfficientAT contract falls out of this unchanged: its
    fixed (x + 4.5) / 5 affine turns 0.0 into 0.9, the value that frontend has
    always used.
    """
    from sed.audio.features import resolve_feature_scaling
    from sed.config import resolved_features

    # Resolve through validation: the fill depends entirely on the normalization
    # stage, which an in-place feature edit would leave describing the old one.
    spec = resolve_feature_scaling(resolved_features(cfg.features))
    if not spec.active:
        return 0.0
    a = np.asarray(spec.a, dtype=np.float32)
    b = np.asarray(spec.b, dtype=np.float32)
    if spec.method == "zscore":
        fill = (0.0 - a) / b
    else:
        fill = np.clip((0.0 - a) / (b - a), 0.0, 1.0).astype(np.float32)
    if fill.size == 1:
        return float(fill[0])
    return torch.from_numpy(fill.reshape(-1, 1))


def _apply_spec_mask(
    spec_t: torch.Tensor, mask_param: int, axis: int, fill: float | torch.Tensor,
) -> torch.Tensor:
    """One SpecAugment mask along ``axis`` (-2 bands, -1 frames), in place.

    Mirrors torchaudio's masking draw — width ~ U[0, param), start ~
    U[0, size − width) — but supports a per-band ``(F, 1)`` fill tensor, which
    torchaudio's scalar ``mask_value`` cannot express.
    """
    size = int(spec_t.shape[axis])
    if size <= 0 or mask_param <= 0:
        return spec_t
    width = float(torch.rand(1).item()) * min(int(mask_param), size)
    start = float(torch.rand(1).item()) * (size - width)
    lo, hi = int(start), int(start + width)
    if hi <= lo:
        return spec_t
    band_axis = axis in (-2, spec_t.ndim - 2)
    fill_value: float | torch.Tensor = fill
    if isinstance(fill, torch.Tensor):
        fill_value = fill.to(dtype=spec_t.dtype)
        if band_axis:
            fill_value = fill_value[lo:hi]
    if band_axis:
        spec_t[..., lo:hi, :] = fill_value
    else:
        spec_t[..., :, lo:hi] = fill_value
    return spec_t


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def _safe_exception_message(exc: BaseException) -> str:
    try:
        msg = str(exc)
    except Exception:
        msg = repr(exc)
    return msg or repr(exc)


def _audio_probe_error(path: str) -> str | None:
    if not path:
        return "missing path"
    wav_path = Path(path)
    if not wav_path.exists():
        return "file does not exist"
    if not wav_path.is_file():
        return "path is not a file"
    try:
        info = sf.info(str(wav_path))
    except Exception as exc:
        return f"{type(exc).__name__}: {_safe_exception_message(exc)}"
    if int(info.frames) <= 0:
        return "empty audio"
    if int(info.samplerate) <= 0:
        return f"invalid sample rate: {info.samplerate}"
    if int(info.channels) <= 0:
        return f"invalid channel count: {info.channels}"
    return None


def _read_csv_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = []
        for lineno, row in enumerate(csv.DictReader(f), start=2):
            row["__csv_line"] = str(lineno)
            rows.append(row)
    return rows


class SedDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        classes: list[str],
        cfg: Config,
        layout: ProjectLayout | None = None,
        *,
        single_label: bool | None = None,
        train: bool = False,
        rows: list[dict] | None = None,
        scan: bool = False,
    ):
        """``scan`` is for tests: no onset detection. A clip longer than the window
        with no recorded onset yields every window from end to end, so items are
        windows and ``window_rows`` maps each one to its row."""
        self.csv_path = Path(csv_path)
        self.cfg = cfg
        self.classes = classes
        self.class_index = {c: i for i, c in enumerate(classes)}
        # Every class with role "negative" (not just the literal `_negative`)
        # is a whole-clip background label: no annotated interval is expected,
        # and the frame-task target is all-zero. See `_has_frame_target` and
        # the frame-target painting below.
        self.negative_role_classes = {
            name for name, role in cfg.class_roles(list(classes)).items()
            if role == "negative"
        }
        self.layout = layout
        self.single_label = is_single_label_loss(cfg) if single_label is None else single_label
        self.target_n = window_sample_count(cfg.model.sample_rate, cfg.features.window_seconds)
        self._crop_jitter_ms = cfg.training.crop_jitter_ms if train else 0

        # Window placement for clips longer than the model window. The transient
        # is put `window_lead_in_s` into the window — the geometry the onset-gated
        # runtime scores — instead of centring the clip, which would crop the
        # event out of most recordings. Locating a transient costs ~30 ms, so
        # results are memoized per clip for the life of the (persistent) worker.
        self._onset_cache: dict[str, int | None] = {}
        self._meta_cache: dict[str, dict] = {}
        # Analysis geometry must follow this run's feature config, not the
        # EfficientAT defaults the augmenter module was last left on.
        from sed.data.augment import set_augment_features

        set_augment_features(cfg)

        # SpecAugment masking on the TRAIN split only — val/test stay clean. It
        # masks feature rows and time frames, so it works for mel bands and
        # linear-frequency bins. The fill value is feature-domain aware and may
        # be a per-band vector for dataset-scaled features.
        self._freq_mask_param = 0
        self._time_mask_param = 0
        self._mask_fill = _specaugment_fill(cfg)
        if train and cfg.training.specaugment_enabled:
            self._freq_mask_param = max(0, int(cfg.training.specaugment_freq_mask))
            self._time_mask_param = max(0, int(cfg.training.specaugment_time_mask))

        self.rows = list(rows) if rows is not None else _read_csv_rows(self.csv_path)

        # Strong frame training only consumes human-confirmed intervals. A
        # negative clip remains useful as an all-zero temporal target; positive
        # weak clips are skipped rather than silently being turned into false
        # negatives.
        if cfg.model.task == "frame":
            self.rows = [row for row in self.rows if self._has_frame_target(row)]
        self.skipped_audio_rows = self._filter_readable_audio_rows()

        # One item per window: (row index, start sample or None for the one
        # window that `load_training_window` frames).
        self._windows: list[tuple[int, int | None]] | None = None
        # Neighbouring windows share a clip, so the last one read is kept.
        self._scan_wave: tuple[str, np.ndarray] | None = None
        if scan:
            self._windows = [
                (idx, start)
                for idx, row in enumerate(self.rows)
                for start in (scan_starts(
                    row["path"], int(cfg.model.sample_rate),
                    float(cfg.features.window_seconds), self._meta(row["path"]),
                ) or [None])
            ]

        # One feature definition drives the whole pipeline: mel+efficientat uses
        # the verified MelExtractor; linear/PCEN use FeatureExtractor.
        self.mel = build_feature_extractor(cfg)

    def _meta(self, path: str) -> dict:
        """Sidecar of one clip, read once per worker."""
        meta = self._meta_cache.get(path)
        if meta is None:
            meta = read_sidecar(path)
            self._meta_cache[path] = meta
        return meta

    def _intervals(self, path: str) -> list[dict]:
        return confirmed_intervals(self._meta(path))

    def _has_frame_target(self, row: dict[str, str]) -> bool:
        if row.get("class_name") in self.negative_role_classes:
            return True
        expected = row.get("class_name", "")
        return any(str(interval.get("label") or "") == expected
                   for interval in self._intervals(row["path"]))

    def __len__(self) -> int:
        return len(self.rows) if self._windows is None else len(self._windows)

    @property
    def window_rows(self) -> list[int]:
        """The row index each item belongs to."""
        if self._windows is None:
            return list(range(len(self.rows)))
        return [idx for idx, _start in self._windows]

    def _row_location(self, row: dict[str, str]) -> str:
        line = row.get("__csv_line") or "?"
        class_name = row.get("class_name") or "?"
        path = row.get("path") or ""
        return f"{self.csv_path}:{line} class={class_name!r} path={path}"

    def _filter_readable_audio_rows(self) -> list[tuple[dict[str, str], str]]:
        kept: list[dict[str, str]] = []
        skipped: list[tuple[dict[str, str], str]] = []
        for row in self.rows:
            err = _audio_probe_error(row.get("path", ""))
            if err is None:
                kept.append(row)
            else:
                skipped.append((row, err))
        self.rows = kept
        if skipped:
            preview = "; ".join(
                f"{self._row_location(row)} ({err})"
                for row, err in skipped[:5]
            )
            if len(skipped) > 5:
                preview += f"; +{len(skipped) - 5} more"
            log.warning(
                "%s: skipped %d unreadable/empty audio row(s), kept %d/%d. %s",
                self.csv_path,
                len(skipped),
                len(kept),
                len(kept) + len(skipped),
                preview,
            )
        return skipped

    def _load(self, path: str, start: int | None = None) -> tuple[np.ndarray, float]:
        """Return the window-fitted wave plus the crop offset in seconds.

        One shared definition (``sed.data.training_window``): the triggering
        microphone's channel, resampled, cropped so the onset sits
        ``cfg.window_lead_in_s()`` into the window — the geometry the
        onset-gated runtime scores. Interval annotations are in original-clip
        time, so the frame-target mapping shifts them by the crop offset.

        ``start`` asks for the window at that sample instead (see ``scan``).
        """
        if start is not None:
            sample_rate = int(self.cfg.model.sample_rate)
            if self._scan_wave is None or self._scan_wave[0] != path:
                self._scan_wave = (path, load_clip_wave(path, sample_rate, self._meta(path)))
            wave = self._scan_wave[1]
            start = max(0, min(start, len(wave) - self.target_n))
            return wave[start:start + self.target_n], start / float(sample_rate)
        return load_training_window(
            path,
            int(self.cfg.model.sample_rate),
            float(self.cfg.features.window_seconds),
            self.cfg.window_lead_in_s(),
            meta=self._meta(path),
            onset_cache=self._onset_cache,
            crop_jitter_ms=self._crop_jitter_ms,
        )

    def __getitem__(self, idx: int):
        start = None
        if self._windows is not None:
            idx, start = self._windows[idx]
        row = self.rows[idx]
        wave, crop_offset_s = self._load(row["path"], start)
        spec = self.mel(wave)
        if isinstance(spec, torch.Tensor):
            spec = spec.numpy()
        spec = spec[0]                     # (n_mels, T) or (C, H, W) for image features

        # A spectrogram feature is 2-D (bands, T) → add the single channel; a
        # colormap image feature is already (C, H, W) → keep its channels.
        spec_t = torch.from_numpy(spec)
        if spec_t.ndim == 2:
            spec_t = spec_t.unsqueeze(0)   # (1, n_mels, T)
        if self._freq_mask_param > 0:
            spec_t = _apply_spec_mask(spec_t, self._freq_mask_param, -2, self._mask_fill)
        if self._time_mask_param > 0:
            spec_t = _apply_spec_mask(spec_t, self._time_mask_param, -1, self._mask_fill)

        if self.cfg.model.task == "frame":
            target = torch.zeros((len(self.classes), spec_t.shape[-1]), dtype=torch.float32)
            if row["class_name"] in self.negative_role_classes and row["class_name"] in self.class_index:
                target[self.class_index[row["class_name"]], :] = 1.0
            duration = float(self.cfg.features.window_seconds)
            for interval in self._intervals(row["path"]):
                label = str(interval.get("label") or "")
                if label not in self.class_index:
                    continue
                # Interval times are original-clip coordinates; shift into the
                # cropped window and drop events that fall outside it.
                onset_s = float(interval["onset_s"]) - crop_offset_s
                offset_s = float(interval["offset_s"]) - crop_offset_s
                if offset_s <= 0.0 or onset_s >= duration:
                    continue
                start = max(
                    0,
                    min(spec_t.shape[-1], round(onset_s / duration * spec_t.shape[-1])),
                )
                end = max(
                    start + 1,
                    min(spec_t.shape[-1], round(offset_s / duration * spec_t.shape[-1])),
                )
                target[self.class_index[label], start:end] = 1.0
            return spec_t, target

        class_idx = self.class_index[row["class_name"]]
        if self.single_label:
            return spec_t, torch.tensor(class_idx, dtype=torch.long)

        target = np.zeros(len(self.classes), dtype=np.float32)
        target[class_idx] = 1.0
        return spec_t, torch.from_numpy(target)


# ---------------------------------------------------------------------------
# DataModule
# ---------------------------------------------------------------------------


class SedDataModule(lightning.LightningDataModule):
    def __init__(self, cfg: Config, project_id: str, dataset_dir: Path | None = None):
        super().__init__()
        self.cfg = cfg
        self.layout = ProjectLayout(project_id)
        self.dataset_dir = Path(dataset_dir) if dataset_dir is not None else self.layout.dataset_dir
        self.single_label = is_single_label_loss(cfg)

    def setup(self, stage: str | None = None) -> None:
        _ = stage
        if getattr(self, "train_ds", None) is not None:
            return  # already split for this run — Lightning may call setup() twice
        with open(self.dataset_dir / "classes.json", encoding="utf-8") as f:
            meta = json.load(f)
        self.classes: list[str] = meta["classes"]

        # Val is not a compose-time artifact: it's carved live out of the
        # train+val pool (train.csv) here, at train start, seeded by
        # dataset.split_seed — deliberately NOT the training seed, so seed
        # replicates vary only the initialisation and data order while every
        # replicate is scored on the same validation clips.
        from sed.data.splits import split_pool_rows_detailed
        pool_rows = _read_csv_rows(self.dataset_dir / "train.csv")
        # 0.0 is a legal choice (train on everything, no validation), so the
        # configured value is used as-is — never replaced by a default.
        train_rows, val_rows, self.split_diagnostics = split_pool_rows_detailed(
            pool_rows,
            val_frac=float(self.cfg.dataset.val_fraction),
            seed=int(self.cfg.dataset.split_seed),
        )
        self.split_modes = dict(self.split_diagnostics.get("modes") or {})

        self.train_ds = SedDataset(
            self.dataset_dir / "train.csv",
            self.classes, self.cfg, layout=self.layout,
            single_label=self.single_label,
            train=True, rows=train_rows,
        )
        self.val_ds = SedDataset(
            self.dataset_dir / "train.csv",
            self.classes, self.cfg, layout=self.layout,
            single_label=self.single_label,
            rows=val_rows,
        )
        self.test_ds = SedDataset(
            self.dataset_dir / "test.csv",
            self.classes, self.cfg, layout=self.layout,
            single_label=self.single_label,
        )
        if len(self.train_ds) == 0:
            raise RuntimeError(
                f"{self.dataset_dir / 'train.csv'} has no readable audio rows after filtering"
            )

    def train_dataloader(self) -> DataLoader:
        drop_last = len(self.train_ds) >= 2 * self.cfg.training.batch_size
        if not drop_last:
            log.warning(
                "train set has %d rows; batch_size=%d. Keeping the partial "
                "last batch (drop_last=False) so we have at least one batch "
                "per epoch. Record more data for production training.",
                len(self.train_ds), self.cfg.training.batch_size,
            )
        sampler = None
        shuffle = True
        if _uses_class_balancing(self.cfg):
            generator = torch.Generator()
            generator.manual_seed(int(self.cfg.training.seed))
            sampler = WeightedRandomSampler(
                _class_balance_weights(
                    self.train_ds.rows,
                    str(self.cfg.training.class_balance),
                    negative_classes=self.train_ds.negative_role_classes,
                ),
                num_samples=len(self.train_ds),
                replacement=True,
                generator=generator,
            )
            shuffle = False
            # The hierarchical contract defines an epoch as exactly one draw
            # per original training row. Do not discard the final partial batch.
            drop_last = False
        return DataLoader(
            self.train_ds,
            batch_size=self.cfg.training.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.cfg.training.num_workers,
            persistent_workers=self.cfg.training.num_workers > 0,
            drop_last=drop_last,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.cfg.training.batch_size,
            shuffle=False,
            num_workers=self.cfg.training.num_workers,
            persistent_workers=self.cfg.training.num_workers > 0,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_ds,
            batch_size=self.cfg.training.batch_size,
            shuffle=False,
            num_workers=self.cfg.training.num_workers,
        )

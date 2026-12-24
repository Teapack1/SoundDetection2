"""The production decision core, in one place.

Turning audio into a trigger is one rule, but it existed three times: the live
runtime (`infer.RealtimeInference`), the FP/1000 sweep (`runtime.calibrate`) and
the clip evaluator (`train.eval._runtime_decisions`). Each rendered the rule
slightly differently, and the differences were not deliberate — the calibrator's
synthetic clock never engaged the refractory that production applies, and the
evaluator drops the temporal state entirely.

This module owns the two halves that must not diverge:

  * `WindowScorer` — one multichannel window to a pooled per-class probability
    (resample, features, backend, mic pooling). Owns no clock and no device, so
    it works identically on a live ring buffer and on a file.
  * `build_arbiter` — the single place the trigger mode becomes a decision rule.

Anything that wants to reproduce production behaviour builds these rather than
re-implementing the chain.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sed.audio.features import window_sample_count
from sed.audio.resample import resample_audio
from sed.config import Config
from sed.runtime.smooth import ContinuousArbiter, TriggerArbiter
from sed.train.objective import logits_to_probabilities

log = logging.getLogger(__name__)


def pool_mic_probabilities(
    probs_per_mic: np.ndarray,
    mic_mode: str,
    negative_idx: set[int] | None,
    target_idx: list[int] | None = None,
) -> np.ndarray:
    """Collapse per-mic class probabilities ``(n_mics, n_classes)`` to ``(n_classes,)``.

    ``best``  — trust the single mic that best heard a target and return its
                *whole* softmax vector (including its own negative-role
                columns). The negative gate then stays self-consistent: it
                reflects the mic that actually heard the event, not the
                quietest off-axis mic. ``target_idx`` names the columns that
                count as "heard a target"; without it every column outside
                ``negative_idx`` does, which lets a mic that mainly heard
                cutlery (a suppressor) win the vote.
    ``mean``  — average across mics.
    ``max`` / ``single`` — per-class maximum across mics. Cheap, but with an
                explicit negative-role class this lets the worst mic's
                negative veto a fire another mic is confident about, hurting
                recall.
    """
    if probs_per_mic.ndim != 2:
        raise ValueError("probs_per_mic must be 2-D (n_mics, n_classes)")
    if mic_mode == "best":
        n_classes = probs_per_mic.shape[1]
        negative_idx = negative_idx or set()
        target_cols = (
            [c for c in target_idx if 0 <= int(c) < n_classes]
            if target_idx is not None
            else [c for c in range(n_classes) if c not in negative_idx]
        )
        scores = (
            probs_per_mic[:, target_cols].max(axis=1)
            if target_cols
            else probs_per_mic.max(axis=1)
        )
        return probs_per_mic[int(np.argmax(scores))]
    if mic_mode == "mean":
        return probs_per_mic.mean(axis=0)
    return probs_per_mic.max(axis=0)  # "max" / "single"


def build_arbiter(
    cfg: Config,
    classes: list[str],
    *,
    thresholds: dict[str, float] | None = None,
    trigger_classes: list[str] | None = None,
) -> ContinuousArbiter | TriggerArbiter:
    """The production arbiter for the configured trigger mode.

    Continuous classification (the default) follows each sound through the
    overlapping windows it appears in. With onset gating on, each transient is
    scored once on its own window, so there is no run of windows to follow and
    every window is decided on the spot. Reproducing production with the other
    rule measures a system that is not deployed.
    """
    roles = cfg.class_roles(classes)
    negative_classes = {cls for cls, role in roles.items() if role == "negative"}
    # Suppressor classes never fire. When the caller has not narrowed the
    # firing set itself (`--target ...`), derive it from the class roles so a
    # `hardnegs`-style output competes for the window without triggering.
    if trigger_classes is None:
        firing = [cls for cls, role in roles.items() if role == "target"]
        if len(firing) != len([c for c in classes if c not in negative_classes]):
            trigger_classes = firing
    thresholds = thresholds if thresholds is not None else cfg.effective_thresholds(classes)
    if not cfg.inference.onset_gating_enabled:
        return ContinuousArbiter(
            classes=classes,
            thresholds=thresholds,
            default_threshold=cfg.inference.default_threshold,
            release=cfg.inference.hysteresis_low,
            consecutive_windows=cfg.inference.consecutive_frames,
            # The first sound stays in the windows for one window length.
            refractory_ms=max(
                float(cfg.inference.trigger_refractory_ms),
                float(cfg.features.window_seconds) * 1000.0,
            ),
            negative_classes=negative_classes,
            margin_to_second_best=cfg.inference.margin_to_second_best,
            trigger_classes=set(trigger_classes) if trigger_classes is not None else None,
            vetoes=cfg.class_vetoes(classes),
            independent_targets=cfg.inference.independent_targets,
        )
    return TriggerArbiter(
        classes=classes,
        thresholds=thresholds,
        smoothers_cfg={
            "median_window": cfg.inference.smoothing_median_window,
            "ema_alpha": cfg.inference.smoothing_ema_alpha,
            "default_threshold": cfg.inference.default_threshold,
            "hysteresis_low": cfg.inference.hysteresis_low,
            "consecutive_frames": 1,
            "smoothing_enabled": False,
        },
        negative_classes=negative_classes,
        margin_to_second_best=cfg.inference.margin_to_second_best,
        global_refractory_ms=cfg.inference.trigger_refractory_ms,
        trigger_classes=set(trigger_classes) if trigger_classes is not None else None,
        vetoes=cfg.class_vetoes(classes),
    )


@dataclass(frozen=True)
class ScoredWindow:
    """One window's scores: pooled decision vector plus the per-mic detail."""

    probs: dict[str, float]
    probs_per_mic: np.ndarray      # (n_mics, n_classes)
    peak_dbfs: float
    rms_dbfs: float


def _dbfs(value: float) -> float:
    return 20.0 * float(np.log10(max(float(value), 1e-12)))


class WindowScorer:
    """Score one multichannel window exactly as the runtime does.

    Deliberately clock-free and device-free: the live runtime feeds it slices of
    a ring buffer, the replay engine feeds it slices of a file, and both get the
    same numbers.
    """

    def __init__(
        self,
        cfg: Config,
        *,
        backend,
        classes: list[str],
        feature_extractor=None,
        active_channels: list[int] | None = None,
        record_sample_rate: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.backend = backend
        self.classes = list(classes)
        # "best" picks the mic that best heard a *firing* class. A suppressor is
        # not evidence that this mic heard the event, so it must not cast the vote.
        roles = cfg.class_roles(self.classes)
        self.negative_idx = {
            i for i, cls in enumerate(self.classes) if roles.get(cls) == "negative"
        }
        self.target_idx = [
            i for i, cls in enumerate(self.classes) if roles.get(cls) == "target"
        ]
        self.mic_mode = cfg.inference.multi_mic_mode
        self.active_channels = list(
            active_channels if active_channels is not None else cfg.inference.inference_channels
        )
        self.record_sample_rate = int(record_sample_rate or cfg.audio.record_sample_rate)
        self.feature_sample_rate = int(cfg.model.sample_rate)
        self.window_seconds = float(cfg.features.window_seconds)
        self.window_input_n = window_sample_count(self.record_sample_rate, self.window_seconds)
        self.window_feature_n = window_sample_count(self.feature_sample_rate, self.window_seconds)

        if feature_extractor is None:
            from sed.audio.features import build_feature_extractor

            feature_extractor = build_feature_extractor(cfg)
        self.mel = feature_extractor

    @classmethod
    def from_model_dir(
        cls,
        cfg: Config,
        model_dir: Path,
        *,
        classes: list[str] | None = None,
        precision: str | None = None,
        active_channels: list[int] | None = None,
        record_sample_rate: int | None = None,
    ) -> "WindowScorer":
        """Build a scorer on the engine the runtime would resolve (IR → ONNX → ckpt)."""
        from sed.runtime.backends import build_inference_backend

        channels = list(
            active_channels if active_channels is not None else cfg.inference.inference_channels
        )
        backend = build_inference_backend(
            cfg, model_dir, prefer=precision, batch_size=max(1, len(channels))
        )
        return cls(
            cfg,
            backend=backend,
            classes=list(classes if classes is not None else cfg.model.classes),
            active_channels=channels,
            record_sample_rate=record_sample_rate,
        )

    def features_for(self, channel_waves: list[np.ndarray]) -> np.ndarray:
        """Stack per-mic windows into one model input batch."""
        specs = []
        for wave in channel_waves:
            w = resample_audio(
                wave, orig_sr=self.record_sample_rate, target_sr=self.feature_sample_rate
            )
            if len(w) != self.window_feature_n:
                w = (w[:self.window_feature_n] if len(w) > self.window_feature_n
                     else np.pad(w, (0, self.window_feature_n - len(w))))
            spec = self.mel(w)
            if hasattr(spec, "numpy"):
                spec = spec.numpy()
            # Drop the extractor's batch axis: (1, bands, T) → (bands, T), or
            # (1, C, H, W) → (C, H, W) for colormap images.
            specs.append(spec[0])
        stacked = np.stack(specs, axis=0).astype(np.float32)
        return stacked[:, None, :, :] if stacked.ndim == 3 else stacked

    def score(self, channel_waves: list[np.ndarray]) -> ScoredWindow:
        batch = self.features_for(channel_waves)
        logits = self.backend.infer(batch)
        probs_per_mic = np.asarray(logits_to_probabilities(logits, self.cfg))
        pooled = pool_mic_probabilities(
            probs_per_mic, self.mic_mode, self.negative_idx, self.target_idx,
        )

        stacked = np.stack([np.asarray(w) for w in channel_waves], axis=-1) if channel_waves else None
        peak = float(np.max(np.abs(stacked))) if stacked is not None and stacked.size else 0.0
        rms = (float(np.sqrt(np.mean(np.square(stacked.mean(axis=-1)))))
               if stacked is not None and stacked.size else 0.0)
        return ScoredWindow(
            probs={c: float(p) for c, p in zip(self.classes, pooled, strict=False)},
            probs_per_mic=probs_per_mic,
            peak_dbfs=_dbfs(peak),
            rms_dbfs=_dbfs(rms),
        )

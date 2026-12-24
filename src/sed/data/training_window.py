"""The one definition of the model window a clip contributes to training.

Training, dataset-fitted feature scaling and INT8 export calibration share
the same baseline framing through :func:`load_training_window`:

1. **channel** — mono clips as stored; a multichannel recording contributes the
   microphone that triggered it (the loudest triggered one), never blindly
   column 0. Prefer per-channel splits (``sed record --split``; mined clips are
   split automatically) — compose trains on those instead of the original.
2. **rate** — resampled to the model rate.
3. **framing** — clips longer than the window are cropped so the onset sits
   ``Config.window_lead_in_s()`` into it, the geometry the onset-gated runtime
   scores. The onset is, best first: a human-confirmed event interval, the
   sidecar's ``onset_offset_s`` (recorder-exact; inherited by augmented
   variants), then the spectral-flux locator. Training alone may request
   jitter within the available recording.

Tests never run the locator. A longer clip with no recorded onset is scored in
overlapping windows from end to end instead (:func:`scan_starts`).

Torch-free: the stats fit runs on page-load paths.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from sed.audio.resample import resample_audio
from sed.data.library import _coerce_float_map, coerce_channel_list

_UNSET = object()

# Step between the windows of a test clip that records no onset. Fixed, so a
# project's live `hop_ms` cannot change a test result.
SCAN_HOP_S = 0.05


def read_sidecar(path: str | Path) -> dict[str, Any]:
    """The clip's JSON sidecar, ``{}`` when it has none.

    A sidecar that exists but cannot be parsed is an error: it carries the
    clip's labels and onset, and silently ignoring it would train on a guess.
    """
    sidecar = Path(path).with_suffix(".json")
    if not sidecar.exists():
        return {}
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 — re-raised with the path
        raise RuntimeError(f"unreadable sidecar {sidecar}: {exc}") from exc
    return meta if isinstance(meta, dict) else {}


def primary_audio_column(meta: dict[str, Any], n_columns: int) -> int:
    """Column of a stored WAV that holds the microphone which triggered it."""
    if n_columns <= 1:
        return 0
    recorded = coerce_channel_list(meta.get("recorded_channels") or meta.get("active_channels"))
    triggered = coerce_channel_list(meta.get("triggered_channels"))
    if not triggered and meta.get("best_channel") is not None:
        triggered = coerce_channel_list([meta.get("best_channel")])
    peaks = _coerce_float_map(meta.get("triggered_peak_dbfs"))
    candidates = [ch for ch in triggered if ch in recorded and recorded.index(ch) < n_columns]
    if not candidates:
        return 0
    best = max(candidates, key=lambda ch: peaks.get(str(ch), float("-inf")))
    return recorded.index(best)


def confirmed_intervals(meta: dict[str, Any]) -> list[dict]:
    return [
        row for row in (meta.get("event_intervals") or [])
        if isinstance(row, dict) and bool(row.get("confirmed"))
    ]


def recorded_onset_s(meta: dict[str, Any]) -> float | None:
    """Onset from metadata: earliest confirmed interval, else ``onset_offset_s``."""
    onsets = []
    for interval in confirmed_intervals(meta):
        try:
            onsets.append(float(interval["onset_s"]))
        except (KeyError, TypeError, ValueError):
            continue
    if onsets:
        return min(onsets)
    value = meta.get("onset_offset_s")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def load_clip_wave(path: str | Path, sample_rate: int, meta: dict[str, Any]) -> np.ndarray:
    """The clip's primary channel at ``sample_rate``."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:  # noqa: BLE001 — re-raised with the path
        raise RuntimeError(f"failed to read audio {str(path)!r}: {type(exc).__name__}: {exc}") from exc
    if data.shape[0] == 0:
        raise RuntimeError(f"failed to read audio {str(path)!r}: empty audio")
    wave = data[:, primary_audio_column(meta, int(data.shape[1]))]
    if int(sr) != int(sample_rate):
        wave = resample_audio(wave, orig_sr=int(sr), target_sr=int(sample_rate))
    return wave


def load_training_window(
    path: str | Path,
    sample_rate: int,
    window_seconds: float,
    lead_in_s: float,
    *,
    meta: dict[str, Any] | None = None,
    onset_cache: dict[str, Any] | None = None,
    crop_jitter_ms: int = 0,
) -> tuple[np.ndarray, float]:
    """``(window, crop_offset_s)`` for one clip — see the module docstring.

    ``crop_offset_s`` maps original-clip times (event intervals) into the
    window. ``onset_cache`` memoises the flux locator per path, never a
    randomized crop. Lightning seeds Python's random module per worker.
    """
    from sed.audio.features import window_sample_count
    from sed.data.augment import _ensure_length

    sample_rate = int(sample_rate)
    meta = read_sidecar(path) if meta is None else meta
    wave = load_clip_wave(path, sample_rate, meta)
    target_n = window_sample_count(sample_rate, float(window_seconds))
    start = 0
    excess = len(wave) - target_n
    if excess > 0:
        onset = _onset_sample(str(path), wave, sample_rate, meta, onset_cache)
        nominal = excess // 2 if onset is None else onset - round(lead_in_s * sample_rate)
        start = min(max(nominal, 0), excess)
        if crop_jitter_ms > 0 and onset is not None:
            radius = round(crop_jitter_ms * sample_rate / 1000)
            # Intersect valid source positions before sampling. Clamping a
            # random draw instead would concentrate samples at the boundaries.
            lo = max(0, nominal - radius)
            hi = min(excess, nominal + radius, onset)
            intervals = confirmed_intervals(meta)
            if intervals:
                # The earliest confirmed onset is the anchor. Keep the end of
                # the last event too, including a possible second impact.
                end = max(round(float(i["offset_s"]) * sample_rate) for i in intervals)
                lo = max(lo, end - target_n)
            else:
                # Without an annotated end, reserve at least half the window
                # for the attack and decay even for a large requested jitter.
                lo = max(lo, onset - target_n // 2)
            # If no safe draw exists, preserve the unjittered crop.
            if lo <= hi:
                start = random.randint(lo, hi)
        wave = wave[start:start + target_n]
    return _ensure_length(wave, target_n), start / float(sample_rate)


def scan_starts(
    path: str | Path,
    sample_rate: int,
    window_seconds: float,
    meta: dict[str, Any],
) -> list[int]:
    """Window starts that cover a whole clip, or ``[]`` when one window is enough.

    One window is enough when the clip fits into it or records where its sound
    is. Starts are samples at the model rate, and the last window ends with the
    clip.
    """
    from sed.audio.features import window_sample_count

    if recorded_onset_s(meta) is not None:
        return []
    info = sf.info(str(path))
    length = int(info.frames * int(sample_rate) / int(info.samplerate))
    last = length - window_sample_count(int(sample_rate), float(window_seconds))
    if last <= 0:
        return []
    return [*range(0, last, max(1, round(SCAN_HOP_S * int(sample_rate)))), last]


def _onset_sample(
    path: str,
    wave: np.ndarray,
    sample_rate: int,
    meta: dict[str, Any],
    cache: dict[str, Any] | None,
) -> int | None:
    if cache is not None:
        cached = cache.get(path, _UNSET)
        if cached is not _UNSET:
            return cached
    onset_s = recorded_onset_s(meta)
    if onset_s is not None:
        onset = int(round(onset_s * sample_rate))
    else:
        from sed.data.augment import _frame_to_sample, _locate_transient_frame

        onset = int(_frame_to_sample(_locate_transient_frame(wave, sample_rate), sample_rate))
    if cache is not None:
        cache[path] = onset
    return onset

"""Find a model's false calls in long recordings that contain no target.

Every window of a recording is scored, 50 ms apart and without onset detection.
The strongest calls are cut out and saved as *pending* mined clips, the same as
clips saved during live detection: a person confirms each one in the Mined tab
before it can train.

Two rules keep the result useful:

* **Which sound may be mined.** A recording used for tests, thresholds or
  validation must never give training clips. Recordings behind the project's
  ``test.csv`` and ``val.csv`` are refused, and so is everything named in
  ``data_library/mining_skip.csv`` (see :class:`SkipList`), which also holds
  the known target moments inside a recording.
* **Variety.** A recording, and sounds that look alike, may each give only a few
  clips, so one ringing plate does not fill the whole set.
"""

from __future__ import annotations

import bisect
import csv
import fnmatch
import hashlib
import json
import logging
import math
import uuid as _uuid
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from sed.config import Config, ProjectLayout, load_config_for_inference_model
from sed.data.library import MINED_CATEGORY, PENDING_REVIEW_STATUS, Library, safe_label

log = logging.getLogger(__name__)

SKIP_LIST_NAME = "mining_skip.csv"
SCAN_LOG_NAME = "scan_log.jsonl"
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}
_BLOCK_SECONDS = 30.0
_BATCH = 32
# Two calls closer than this are one sound.
_SAME_SOUND_S = 0.5

ScoreWindows = Callable[[list[np.ndarray], int], np.ndarray]


class MiningCancelled(Exception):
    """The caller asked the scan to stop; nothing was written."""


@dataclass(frozen=True)
class MiningSettings:
    max_clips: int = 100          # clips to listen to after one scan
    per_recording: int = 10       # clips one recording may give
    per_kind: int = 4             # clips that may look alike
    min_score: float = 0.2        # calls below this are not worth hearing
    hop_s: float = 0.05
    clip_s: float = 1.2           # saved length; training crops its own window
    kind_similarity: float = 0.88  # checked by eye on real recordings, 29 Dec 2026

    def __post_init__(self) -> None:
        if self.max_clips < 1 or self.per_recording < 1 or self.per_kind < 1:
            raise ValueError("clip limits must be at least 1")
        if not 0.0 <= self.min_score < 1.0:
            raise ValueError("the lowest score must be at least 0 and below 1")
        if self.hop_s <= 0 or self.clip_s <= 0:
            raise ValueError("step and clip length must be positive")


@dataclass
class Call:
    """One moment where the model heard a target."""

    recording: Path
    recording_id: str
    channel: int
    start_s: float                # start of the scored window
    class_name: str
    score: float
    probs: dict[str, float]


@dataclass
class RecordingScan:
    path: Path
    recording_id: str
    duration_s: float
    scored_s: float
    calls: list[Call]


@dataclass
class MiningResult:
    recordings: list[RecordingScan] = field(default_factory=list)
    refused: list[tuple[Path, str]] = field(default_factory=list)
    selected: list[Call] = field(default_factory=list)
    saved: list[Path] = field(default_factory=list)
    left_out: Counter = field(default_factory=Counter)

    @property
    def hours(self) -> float:
        return sum(r.scored_s for r in self.recordings) / 3600.0

    def summary(self) -> dict:
        return {
            "recordings": len(self.recordings),
            "hours": round(self.hours, 3),
            "calls": sum(len(r.calls) for r in self.recordings),
            "selected": len(self.selected),
            "saved": len(self.saved),
            "left_out": dict(self.left_out),
            "refused": [{"path": str(p), "reason": why} for p, why in self.refused],
            "per_recording": [
                {
                    "name": r.path.name,
                    "minutes": round(r.scored_s / 60.0, 1),
                    "calls": len(r.calls),
                    "selected": sum(1 for c in self.selected if c.recording == r.path),
                }
                for r in self.recordings
            ],
        }


class SkipList:
    """Recordings, or parts of them, that must not be mined.

    CSV columns: ``file,start_s,end_s,sha256,reason``. ``file`` is a file name
    or a full path, ``*`` allowed. Without times the whole recording is refused;
    an empty ``end_s`` means "to the end". ``sha256`` instead of ``file`` also
    catches renamed copies.
    """

    COLUMNS = ("file", "start_s", "end_s", "sha256", "reason")

    def __init__(self, rows: Iterable[dict[str, str]] = ()):
        self.rows: list[dict] = []
        for number, row in enumerate(rows, 2):
            name = str(row.get("file") or "").strip()
            digest = str(row.get("sha256") or "").strip().lower()
            if not name and not digest:
                raise ValueError(f"{SKIP_LIST_NAME} line {number}: needs a file or a sha256")
            try:
                start = float(row["start_s"]) if str(row.get("start_s") or "").strip() else None
                end = float(row["end_s"]) if str(row.get("end_s") or "").strip() else None
            except ValueError as exc:
                raise ValueError(f"{SKIP_LIST_NAME} line {number}: {exc}") from exc
            if start is not None and end is not None and end <= start:
                raise ValueError(f"{SKIP_LIST_NAME} line {number}: end_s must be after start_s")
            self.rows.append({
                "file": name, "sha256": digest, "start": start, "end": end,
                "reason": str(row.get("reason") or "").strip() or "on the skip list",
            })

    @classmethod
    def load(cls, path: Path) -> SkipList:
        if not path.exists():
            return cls()
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            missing = {"file"} - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path} has no 'file' column")
            return cls(reader)

    def spans(self, path: Path, digest: str) -> tuple[str | None, list[tuple[float, float]]]:
        """``(reason to refuse the whole recording, parts to skip)``."""
        full = str(path.resolve())
        spans: list[tuple[float, float]] = []
        for row in self.rows:
            named = bool(row["file"]) and (
                fnmatch.fnmatchcase(path.name, row["file"])
                or fnmatch.fnmatchcase(full, row["file"])
            )
            if not named and not (row["sha256"] and row["sha256"] == digest):
                continue
            if row["start"] is None and row["end"] is None:
                return row["reason"], []
            spans.append((
                row["start"] or 0.0,
                math.inf if row["end"] is None else row["end"],
            ))
        return None, sorted(spans)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def find_recordings(paths: Iterable[Path]) -> list[Path]:
    """Audio files among ``paths``; folders are searched to the bottom."""
    found: dict[Path, None] = {}
    for path in paths:
        path = Path(path).expanduser()
        if path.is_dir():
            files = sorted(
                p for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES
            )
        elif path.is_file():
            files = [path]
        else:
            raise FileNotFoundError(f"no such file or folder: {path}")
        for file in files:
            found.setdefault(file.resolve())
    return list(found)


def held_out_sources(layout: ProjectLayout) -> dict[Path, str]:
    """Recordings that the project's test and validation clips came from."""
    held: dict[Path, str] = {}
    for name, reason in (("test.csv", "test"), ("val.csv", "validation")):
        listing = layout.dataset_dir / name
        if not listing.exists():
            continue
        with open(listing, newline="", encoding="utf-8") as f:
            clips = [Path(row["path"]) for row in csv.DictReader(f) if row.get("path")]
        for clip in clips:
            sources = [clip]
            sidecar = clip.with_suffix(".json")
            if sidecar.exists():
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                sources += [
                    Path(str(meta[key])) for key in ("source_path", "original_source")
                    if meta.get(key)
                ]
            for source in sources:
                held.setdefault(source.resolve(), f"used by the project's {reason} clips")
    return held


def _window_starts(
    n_samples: int, window_n: int, hop_n: int, skip: list[tuple[int, int]],
) -> Iterator[int]:
    """Starts of the windows that touch no skipped part (``skip`` is merged)."""
    index = 0
    for start in range(0, n_samples - window_n + 1, hop_n):
        while index < len(skip) and skip[index][1] <= start:
            index += 1
        if index < len(skip) and skip[index][0] < start + window_n:
            continue
        yield start


def _merge(spans: list[tuple[float, float]], rate: int, n: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        a = max(0, math.floor(start * rate))
        b = n if math.isinf(end) else min(n, math.ceil(end * rate))
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def scan_recording(
    path: Path,
    recording_id: str,
    score_windows: ScoreWindows,
    *,
    classes: list[str],
    targets: list[str],
    window_s: float,
    settings: MiningSettings,
    skip: list[tuple[float, float]] | None = None,
    on_seconds: Callable[[float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> RecordingScan:
    """Score one recording and return its separate calls, strongest first."""
    target_idx = [classes.index(name) for name in targets]
    with sf.SoundFile(str(path)) as f:
        rate, channels, total = int(f.samplerate), int(f.channels), int(f.frames)
        window_n = round(window_s * rate)
        hop_n = max(1, round(settings.hop_s * rate))
        spans = _merge(list(skip or []), rate, total)
        starts = list(_window_starts(total, window_n, hop_n, spans))
        tracks: dict[int, list[np.ndarray]] = {ch: [] for ch in range(channels)}
        block_n = max(window_n, round(_BLOCK_SECONDS * rate))
        at = 0
        while at < len(starts):
            if cancelled is not None and cancelled():
                raise MiningCancelled
            first = starts[at]
            until = bisect.bisect_right(starts, first + block_n - window_n, lo=at)
            f.seek(first)
            block = f.read(starts[until - 1] + window_n - first, dtype="float32", always_2d=True)
            for ch in range(channels):
                waves = [
                    block[s - first:s - first + window_n, ch] for s in starts[at:until]
                ]
                tracks[ch].append(np.asarray(score_windows(waves, rate)))
            at = until
            if on_seconds is not None:
                on_seconds((starts[at - 1] + window_n) / rate)

    peaks: list[Call] = []
    times = np.asarray(starts) / rate
    for ch, parts in tracks.items():
        if not parts:
            continue
        probs = np.concatenate(parts)
        best = probs[:, target_idx]
        strength = best.max(axis=1)
        # The first of equal neighbours counts as the peak.
        left = np.concatenate(([-np.inf], strength[:-1]))
        right = np.concatenate((strength[1:], [-np.inf]))
        for i in np.flatnonzero(
            (strength >= settings.min_score) & (strength > left) & (strength >= right)
        ):
            peaks.append(Call(
                recording=path, recording_id=recording_id, channel=ch,
                start_s=float(times[i]),
                class_name=targets[int(best[i].argmax())],
                score=float(strength[i]),
                probs={c: float(p) for c, p in zip(classes, probs[i], strict=True)},
            ))
    return RecordingScan(
        path=path, recording_id=recording_id, duration_s=total / rate,
        scored_s=len(starts) * hop_n / rate, calls=_separate(peaks),
    )


def _separate(peaks: list[Call]) -> list[Call]:
    """One call per sound, on the microphone where it was strongest."""
    kept: list[Call] = []
    taken: list[float] = []
    for call in sorted(peaks, key=lambda c: (-c.score, c.start_s, c.channel)):
        i = bisect.bisect_left(taken, call.start_s)
        near = taken[max(0, i - 1):i + 1]
        if any(abs(t - call.start_s) < _SAME_SOUND_S for t in near):
            continue
        taken.insert(i, call.start_s)
        kept.append(call)
    return kept


def _read_part(path: Path, channel: int, start_s: float, seconds: float) -> tuple[np.ndarray, int, float]:
    """``(audio, rate, real start)``; the part is moved to stay inside the file."""
    with sf.SoundFile(str(path)) as f:
        rate = int(f.samplerate)
        n = min(round(seconds * rate), f.frames)
        start = min(max(0, round(start_s * rate)), f.frames - n)
        f.seek(start)
        return f.read(n, dtype="float32", always_2d=True)[:, channel], rate, start / rate


def _spectrum_shape(spec: np.ndarray) -> np.ndarray:
    """Average and variation per band. Loudness and exact timing drop out."""
    flat = np.asarray(spec, dtype=np.float64).reshape(-1, spec.shape[-2], spec.shape[-1])[0]
    parts = []
    for part in (flat.mean(axis=1), flat.std(axis=1)):
        part = part - part.mean()
        parts.append(part / (np.linalg.norm(part) or 1.0))
    return np.concatenate(parts) / math.sqrt(2.0)


def select_calls(
    scans: list[RecordingScan],
    settings: MiningSettings,
    *,
    look: Callable[[Call], np.ndarray],
    known: dict[str, list[float]] | None = None,
) -> tuple[list[Call], Counter]:
    """The strongest calls within the limits per recording and per kind."""
    left_out: Counter = Counter()
    per_recording: Counter = Counter()
    kinds: list[list[np.ndarray]] = []
    chosen: list[Call] = []
    calls = sorted(
        (c for scan in scans for c in scan.calls),
        key=lambda c: (-c.score, c.recording_id, c.start_s),
    )
    for call in calls:
        if any(abs(t - call.start_s) < _SAME_SOUND_S
               for t in (known or {}).get(call.recording_id, ())):
            left_out["mined before"] += 1
            continue
        if per_recording[call.recording_id] >= settings.per_recording:
            left_out["over the limit per recording"] += 1
            continue
        if len(chosen) >= settings.max_clips:
            left_out["over the clip limit"] += 1
            continue
        shape = look(call)
        # Compared with every clip of a kind, so a kind can't start twice
        # because its first clip was an unusual one.
        likeness, kind = max(
            ((float(member @ shape), k) for k, members in enumerate(kinds) for member in members),
            default=(-1.0, -1),
        )
        if likeness < settings.kind_similarity:
            kinds.append([shape])
        elif len(kinds[kind]) >= settings.per_kind:
            left_out["too many that look alike"] += 1
            continue
        else:
            kinds[kind].append(shape)
        per_recording[call.recording_id] += 1
        chosen.append(call)
    return chosen, left_out


def _known_calls(scan_log: Path) -> dict[str, list[float]]:
    known: dict[str, list[float]] = {}
    if scan_log.exists():
        for line in scan_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                known.setdefault(str(row["recording_id"]), []).append(float(row["start_s"]))
    return known


class _ModelScorer:
    """Any number of single-microphone windows through one model bundle."""

    def __init__(self, cfg: Config, model_dir: Path):
        from sed.runtime.backends import build_inference_backend

        self.cfg = cfg
        self.backend = build_inference_backend(cfg, model_dir, batch_size=_BATCH)
        self._scorers: dict[int, object] = {}

    def _scorer(self, rate: int):
        from sed.runtime.scoring import WindowScorer

        if rate not in self._scorers:
            self._scorers[rate] = WindowScorer(
                self.cfg, backend=self.backend, classes=list(self.cfg.model.classes),
                active_channels=[0], record_sample_rate=rate,
            )
        return self._scorers[rate]

    def features(self, waves: list[np.ndarray], rate: int) -> np.ndarray:
        return self._scorer(rate).features_for(waves)

    def __call__(self, waves: list[np.ndarray], rate: int) -> np.ndarray:
        from sed.train.objective import logits_to_probabilities

        out = []
        for i in range(0, len(waves), _BATCH):
            batch = self.features(waves[i:i + _BATCH], rate)
            n = len(batch)
            if n < _BATCH:  # the compiled model has a fixed batch size
                batch = np.concatenate([batch, np.repeat(batch[-1:], _BATCH - n, axis=0)])
            out.append(np.asarray(logits_to_probabilities(self.backend.infer(batch), self.cfg))[:n])
        return np.concatenate(out)


def mine_recordings(
    project_id: str,
    paths: Iterable[Path],
    *,
    model_id: str = "",
    settings: MiningSettings | None = None,
    write: bool = True,
    progress: Callable[[dict], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> MiningResult:
    """Scan recordings with one of the project's models and save its calls."""
    settings = settings or MiningSettings()
    layout = ProjectLayout(project_id)
    cfg = load_config_for_inference_model(project_id, model_id)
    model_dir = layout.models_dir / cfg.deploy.active_model
    classes = list(cfg.model.classes)
    roles = cfg.class_roles(classes)
    targets = [c for c in classes if roles.get(c) == "target"]
    if not targets:
        raise ValueError(f"model {model_dir.name} has no target class")

    library = Library()
    scan_log = library.root / MINED_CATEGORY / SCAN_LOG_NAME
    skip_list = SkipList.load(library.root / SKIP_LIST_NAME)
    held_out = held_out_sources(layout)
    files = find_recordings(paths)
    if not files:
        raise ValueError("no audio files found")

    result = MiningResult()
    accepted: list[tuple[Path, str, list[tuple[float, float]], float]] = []
    seen: set[str] = set()
    for path in files:
        if path in held_out:
            result.refused.append((path, held_out[path]))
            continue
        try:
            seconds = sf.info(str(path)).duration
        except sf.LibsndfileError as exc:
            result.refused.append((path, f"cannot be read: {exc}"))
            continue
        digest = file_sha256(path)
        reason, spans = skip_list.spans(path, digest)
        if reason is not None:
            result.refused.append((path, reason))
            continue
        if seconds < float(cfg.features.window_seconds):
            result.refused.append((path, "shorter than one model window"))
            continue
        if digest in seen:
            result.refused.append((path, "a copy of another recording in this scan"))
            continue
        seen.add(digest)
        accepted.append((path, digest[:12], spans, seconds))

    scorer = _ModelScorer(cfg, model_dir)
    total_s = sum(seconds for *_, seconds in accepted)
    done_s = 0.0
    for path, recording_id, spans, seconds in accepted:
        def report(at: float, base: float = done_s, name: str = path.name) -> None:
            if progress is not None:
                progress({"done_s": base + at, "total_s": total_s, "name": name})

        report(0.0)
        result.recordings.append(scan_recording(
            path, recording_id, scorer, classes=classes, targets=targets,
            window_s=float(cfg.features.window_seconds), settings=settings, skip=spans,
            on_seconds=report, cancelled=cancelled,
        ))
        done_s += seconds

    window_s = float(cfg.features.window_seconds)

    def look(call: Call) -> np.ndarray:
        wave, rate, _ = _read_part(call.recording, call.channel, call.start_s, window_s)
        return _spectrum_shape(scorer.features([wave], rate)[0])

    result.selected, result.left_out = select_calls(
        result.recordings, settings, look=look, known=_known_calls(scan_log),
    )
    if write:
        for call in result.selected:
            result.saved.append(
                _save(call, cfg, project_id, model_dir, library, scan_log, settings))
    return result


def _save(
    call: Call, cfg: Config, project_id: str, model_dir: Path,
    library: Library, scan_log: Path, settings: MiningSettings,
) -> Path:
    """Write one pending clip, its sidecar, its library row and its log line."""
    window_s = float(cfg.features.window_seconds)
    clip_s = max(settings.clip_s, window_s)
    wave, rate, clip_start = _read_part(
        call.recording, call.channel, call.start_s - (clip_s - window_s) / 2, clip_s,
    )
    clip_uuid = _uuid.uuid4().hex
    out_dir = library.mined_dir(call.class_name)
    # Ends in a word and holds no run of nine digits: the splitter would read a
    # trailing number or a time stamp as a separate recording and could put
    # clips of one recording on both sides of the split.
    wav = out_dir / (
        f"rec{call.recording_id}_c{call.channel}_t{round(call.start_s * 1000):08d}"
        f"_{safe_label(project_id)}_{clip_uuid[:8]}_mined.wav"
    )
    sf.write(str(wav), wave, rate, subtype="PCM_16")

    now = datetime.now(UTC).isoformat()
    percent = {c: round(p * 100.0, 3) for c, p in call.probs.items()}
    peak = float(np.max(np.abs(wave))) if wave.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(wave)))) if wave.size else 0.0
    session = f"mined-{call.recording_id}"
    minutes, seconds = divmod(call.start_s, 60)
    sidecar = {
        "schema_version": 3,
        "category": MINED_CATEGORY,
        "label": call.class_name,
        "class_name": call.class_name,
        "predicted_class": call.class_name,
        "project_id": project_id,
        "density": "normal",
        "review_status": PENDING_REVIEW_STATUS,
        "uuid": clip_uuid,
        # One recording is one group: its clips stay on one side of the split.
        "session_id": session,
        "source_split_group": session,
        "source_path": str(call.recording),
        "original_source": str(call.recording),
        "source_start_s": clip_start,
        "origin": "recording_scan",
        "created_at": now,
        "recorded_at": "",
        "kind": "scan",
        "confidence": call.score,
        "sample_rate": rate,
        "channels": 1,
        "channel_count": 1,
        "clip_kind": "mono",
        "best_channel": call.channel,
        "duration_s": len(wave) / rate,
        # Training puts this moment `window_lead_in_s` into its window, so the
        # crop is the very window the model fired on.
        "onset_offset_s": call.start_s - clip_start + cfg.window_lead_in_s(),
        "peak_dbfs": 20.0 * math.log10(max(peak, 1e-12)),
        "rms_dbfs": 20.0 * math.log10(max(rms, 1e-12)),
        "model_dir": str(model_dir.resolve()),
        "active_model": model_dir.name,
        "classes": list(cfg.model.classes),
        "probs": call.probs,
        "probs_percent": percent,
        "tags": ["mined", "scan", call.class_name],
        "description": f"{call.recording.name} at {int(minutes)}:{seconds:05.2f}",
    }
    wav.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    library.append_sidecar(wav)
    with open(scan_log, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "recording_id": call.recording_id, "recording": str(call.recording),
            "channel": call.channel, "start_s": call.start_s, "class": call.class_name,
            "score": call.score, "project": project_id, "model": model_dir.name,
            "clip": wav.name, "at": now,
        }) + "\n")
    return wav


__all__ = [
    "Call",
    "MiningCancelled",
    "MiningResult",
    "MiningSettings",
    "RecordingScan",
    "SkipList",
    "find_recordings",
    "mine_recordings",
    "scan_recording",
    "select_calls",
]

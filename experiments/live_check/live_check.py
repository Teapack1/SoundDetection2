"""Play recordings through the app's own live detection: Continuous against Onset.

The audio goes block by block through `RealtimeInference`, the class that runs
live, with its real loop, onset detectors, model and trigger rules. Only the
sound card and the clock are replaced, so audio time is exact and the run goes
as fast as the computer allows. Nothing is written except the --out folder.

    PYTHONPATH=<new code>/src python -B live_check.py --project cheers \
        --background <held-out venue recordings> --out <a new folder>

Four kinds of stream, the same audio for both modes:
  background  no clinks at all: every trigger is false
  impacts     cutlery, claps and other sounds, one every few seconds: every trigger is false
  clinks      one frozen-test clip every few seconds, at several levels
  pairs       two different glasses a short time apart (clips with a stored moment)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time as real_time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

import sed.runtime.infer as infer
import sed.runtime.smooth as smooth
from sed.audio.capture import RingBuffer
from sed.audio.resample import resample_audio
from sed.config import ProjectLayout, TargetCfg, load_config_for_inference_model
from sed.data.training_window import primary_audio_column, read_sidecar, recorded_onset_s

MODES = {"continuous": False, "onset": True}
WARM_UP_S = 8.0     # the onset detector needs about 5 s to learn the background
GRACE_S = 0.5       # a trigger this long after a clip's end still belongs to it
FADE_S = 0.02


# ---- the live app without a sound card ----------------------------------------------


class Clock:
    """Stands in for `time` inside the app: sleeping plays the next audio block."""

    perf_counter = staticmethod(real_time.perf_counter)

    def __init__(self, audio: np.ndarray, sample_rate: int, blocksize: int):
        self.audio, self.sample_rate, self.blocksize = audio, sample_rate, blocksize
        self.at = 0
        self.runtime = None

    def monotonic(self) -> float:
        return self.at / self.sample_rate

    time = monotonic

    def sleep(self, _seconds: float) -> None:
        if self.at >= len(self.audio):
            self.runtime._stop.set()
            return
        block = self.audio[self.at:self.at + self.blocksize, None]
        self.at += len(block)
        capture = self.runtime.capture
        capture.ring.write(block)
        if capture.on_block is not None:
            capture.on_block(block, capture.ring.write_idx)


class NoSoundCard:
    def __init__(self, *, sample_rate, channels, ring_seconds, on_block=None, **_unused):
        self.ring = RingBuffer(int(ring_seconds * sample_rate), channels)
        self.on_block = on_block

    def start(self): ...
    def stop(self): ...


class Player:
    """Runs streams through the app. Windows are scored once and reused, because
    a threshold changes the decision but not the scores."""

    def __init__(self, project: str, model: str, hop_ms: int = 50, score=None):
        self.project, self.model, self.hop_ms, self.score = project, model, hop_ms, score
        self._scores: dict[tuple[str, str], list] = {}
        self._backend = None

    def config(self, mode: str, threshold: float | None = None):
        cfg = load_config_for_inference_model(self.project, self.model)
        cfg.inference.onset_gating_enabled = MODES[mode]
        cfg.inference.hop_ms = self.hop_ms
        cfg.inference.inference_channels = [0]
        cfg.inference.multi_mic_mode = "single"
        if threshold is not None:
            for name, role in cfg.class_roles(list(cfg.model.classes)).items():
                if role == "target":
                    cfg.targets.setdefault(name, TargetCfg()).threshold = threshold
        return cfg

    def _build_backend(self, *args, **kwargs):
        if self._backend is None:
            self._backend = self._real_build(*args, **kwargs)
        return self._backend

    def play(self, name: str, audio: np.ndarray, mode: str, threshold: float | None = None) -> dict:
        cfg = self.config(mode, threshold)
        clock = Clock(audio.astype(np.float32), cfg.audio.record_sample_rate, cfg.audio.blocksize)
        kept = (infer.time, smooth.time, infer.AudioCapture, infer.build_inference_backend)
        self._real_build = kept[3]
        infer.time = smooth.time = clock
        infer.AudioCapture, infer.build_inference_backend = NoSoundCard, self._build_backend
        triggers: list[dict] = []
        try:
            runtime = clock.runtime = infer.RealtimeInference(
                cfg, self.project,
                on_trigger=lambda ev: triggers.append(
                    {"t": clock.monotonic(), "class": ev.class_name, "score": float(ev.confidence)}),
            )
            self._reuse_scores(runtime, (name, mode))
            while clock.at < runtime.window_input_n:
                clock.sleep(0)
            runtime._loop()
        finally:
            infer.time, smooth.time, infer.AudioCapture, infer.build_inference_backend = kept
        stats = runtime.stats
        if runtime.failed or stats["loop_errors"] or stats["output_errors"] or stats["windows_skipped"]:
            raise RuntimeError(f"{name}/{mode} did not run cleanly: {runtime.failed or stats}")
        return {"triggers": triggers, "windows": stats["windows"], "seconds": len(audio) / clock.sample_rate}

    def _reuse_scores(self, runtime, key) -> None:
        stored = self._scores.setdefault(key, [])
        first = not stored
        replay = iter(stored)
        score = runtime._score_window if self.score is None else (
            lambda waves: self.score(runtime, waves))

        def scored(waves):
            if not first:
                return next(replay)
            stored.append(score(waves))
            return stored[-1]

        runtime._score_window = scored


# ---- audio --------------------------------------------------------------------------


def load_mono(path: str | Path, rate: int) -> tuple[np.ndarray, float | None]:
    """One microphone of a recording, and the stored moment of its sound."""
    meta = read_sidecar(path)
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wave = data[:, primary_audio_column(meta, data.shape[1])]
    if sr != rate:
        wave = resample_audio(wave, orig_sr=sr, target_sr=rate)
    return np.asarray(wave, dtype=np.float32), recorded_onset_s(meta)


def faded(wave: np.ndarray, n: int) -> np.ndarray:
    n = min(n, len(wave) // 2)
    ramp = np.sin(np.linspace(0, np.pi / 2, n, dtype=np.float32)) if n else np.zeros(0, np.float32)
    out = wave.copy()
    if n:
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
    return out


def unseen_files(sources: list[Path], names: set[str], sessions: set[str]) -> tuple[list[Path], int]:
    """Recordings the model has never seen; the second number counts those left out.

    A source is a recording, a folder, or a .txt file with one path per line."""
    found: list[Path] = []
    for s in sources:
        if s.suffix == ".txt":
            found += [Path(line) for line in s.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            found += sorted(s.rglob("*")) if s.is_dir() else [s]
    found = [p for p in found if p.suffix.lower() in {".wav", ".flac"}]
    fresh = [p for p in found
             if p.name not in names and read_sidecar(p).get("session_id") not in sessions]
    return fresh, len(found) - len(fresh)


def make_bed(files: list[Path], rate: int, seconds: float, rng, dbfs: float | None = None) -> tuple[np.ndarray, dict]:
    """Recordings joined with long equal-power crossfades. Audio is never repeated.

    Nearly half of a short clip fades, so that a join isn't an onset of its own.
    ``dbfs`` brings every recording to that RMS level, for noise that was
    recorded with another gain than the clinks.
    """
    n = int(seconds * rate)
    bed, at, used, lengths = np.zeros(n + rate, np.float32), 0, 0, []
    fade = 0
    for i in rng.permutation(len(files)):
        if at >= n:
            break
        wave, _ = load_mono(files[i], rate)
        if dbfs is not None:
            rms = float(np.sqrt(np.mean(wave ** 2)))
            if rms <= 0.0:
                continue
            wave = wave * (10 ** (dbfs / 20) / rms)
        previous, fade = fade, int(min(0.45 * len(wave), 0.25 * rate))
        at = max(0, at - min(previous, fade))
        wave = faded(wave, fade)[: len(bed) - at]
        bed[at:at + len(wave)] += wave
        lengths.append(len(wave) / rate)
        at += len(wave)
        used += 1
    end = min(at, n)
    level = 20 * np.log10(np.sqrt(np.mean(bed[:end] ** 2)) + 1e-12) if end else float("-inf")
    return bed[:end], {"files": used, "rms dbfs": round(float(level), 1), "seconds": round(end / rate, 1),
                       "median_file_s": round(float(np.median(lengths)), 2) if lengths else 0.0}


def place_clips(bed, clips, rate, level_db, rng) -> tuple[np.ndarray, list[dict]]:
    audio, events, at = bed.copy(), [], int(WARM_UP_S * rate)
    for clip in clips:
        n = len(clip["wave"])
        at += int(rng.uniform(2.0, 3.0) * rate)
        if at + n + rate > len(audio):
            break
        audio[at:at + n] += faded(clip["wave"], int(FADE_S * rate)) * 10 ** (level_db / 20)
        events.append({"id": clip["id"], "class": clip["class"], "impact": clip.get("impact", False),
                       "start": at / rate, "end": (at + n) / rate,
                       "moment": None if clip["moment"] is None else at / rate + clip["moment"]})
        at += n
    return audio[: at + 2 * rate], events


def place_pairs(bed, clips, rate, gap_ms, rng) -> tuple[np.ndarray, list[dict]]:
    """Each marked clip together with one of another glass, `gap_ms` later."""
    marked = [c for c in clips if c["moment"] is not None]
    audio, events, at = bed.copy(), [], int(WARM_UP_S * rate)
    for i, first in enumerate(marked):
        others = [c for c in marked if c["class"] != first["class"]]
        if not others:
            break
        second = others[int(rng.integers(len(others)))]
        at += int(rng.uniform(3.0, 4.0) * rate)
        hit = at + rate
        ends = []
        for clip, moment in ((first, hit), (second, hit + int(gap_ms * rate / 1000))):
            start = moment - int(clip["moment"] * rate)
            wave = faded(clip["wave"], int(FADE_S * rate))
            if start < 0 or start + len(wave) + rate > len(audio):
                return audio[: at + rate], events
            audio[start:start + len(wave)] += wave
            ends.append(start + len(wave))
        events.append({"id": f"pair{i}", "classes": [first["class"], second["class"]],
                       "start": at / rate, "end": max(ends) / rate})
        at = max(ends)
    return audio[: at + 2 * rate], events


# ---- counting -----------------------------------------------------------------------


def belongs(trigger: dict, event: dict) -> bool:
    return event["start"] <= trigger["t"] <= event["end"] + GRACE_S


def count_clips(events, triggers) -> dict:
    outcome, delays, extra = {}, [], 0
    for ev in events:
        mine = [t for t in triggers if belongs(t, ev)]
        right = [t for t in mine if t["class"] == ev["class"]]
        outcome[ev["id"]] = "found" if right else "wrong glass" if mine else "missed"
        extra += max(0, len(mine) - 1)
        if right and ev["moment"] is not None:
            delays.append(1000 * (right[0]["t"] - ev["moment"]))
    tally = Counter(outcome.values())
    by_class = {c: f"{sum(outcome[e['id']] == 'found' for e in events if e['class'] == c)}/"
                   f"{sum(e['class'] == c for e in events)}" for c in sorted({e["class"] for e in events})}
    return {"clinks": len(events), "found": tally["found"], "found by class": by_class, "wrong glass": tally["wrong glass"],
            "missed": tally["missed"], "extra triggers": extra,
            "triggers outside clips": sum(not any(belongs(t, e) for e in events) for t in triggers),
            "median delay ms": round(float(np.median(delays))) if delays else None, "outcome": outcome}


def count_impacts(events, triggers) -> dict:
    fired = [e for e in events if any(belongs(t, e) for t in triggers)]
    return {"impacts": len(events), "called a glass": len(fired),
            "by kind": dict(Counter(e["class"] for e in fired))}


def count_pairs(events, triggers) -> dict:
    both = one = 0
    for ev in events:
        got = {t["class"] for t in triggers if belongs(t, ev)} & set(ev["classes"])
        both += len(got) == 2
        one += len(got) == 1
    return {"pairs": len(events), "both": both, "one": one, "none": len(events) - both - one}


# ---- the check ----------------------------------------------------------------------


def seen_in_training(model_dir: Path) -> tuple[set[str], set[str]]:
    """File names and recording sessions the model was trained or validated on."""
    names, sessions = set(), set()
    for split in ("train.csv", "val.csv"):
        with open(model_dir / "dataset" / split, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                names.add(Path(row["path"]).name)
                sessions.add(row["session_id"])
    return names, sessions - {""}


def one_per_strike(paths: list, rng) -> list[int]:
    """Indexes in random order, one microphone per strike: files of one strike
    share the recording time their names start with."""
    kept, strikes = [], set()
    for i in rng.permutation(len(paths)):
        name = Path(paths[i]).name
        strike = name.split("_")[0] if name[:8].isdigit() else name
        if strike not in strikes:
            strikes.add(strike)
            kept.append(int(i))
    return kept


def load_clips(files: list[tuple[str, str]], rate: int, rng, limit: int | None, impact=False) -> tuple[list[dict], int]:
    """(path, class) pairs to clips; the second number counts unreadable files."""
    clips, unreadable = [], 0
    for i in one_per_strike([p for p, _ in files], rng)[:limit]:
        path, name = files[i]
        try:
            wave, moment = load_mono(path, rate)
        except Exception as exc:  # noqa: BLE001 - counted and reported
            logging.warning("left out %s: %s", path, exc)
            unreadable += 1
            continue
        clips.append({"id": Path(path).name, "class": name, "wave": wave, "moment": moment, "impact": impact})
    return clips, unreadable


def test_files(path: Path, targets: set[str]) -> list[tuple[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return [(r["path"], r["class_name"]) for r in csv.DictReader(f) if r["class_name"] in targets]


def run(player: Player, bed, clips, impacts, *, levels, gaps, thresholds, seed) -> dict:
    rate = player.config("continuous").audio.record_sample_rate
    # Built one at a time: half an hour of audio takes about 350 MB.
    streams = {"background": lambda: (bed, None)}
    if impacts:
        streams["impacts"] = lambda: place_clips(bed, impacts, rate, 0, np.random.default_rng(seed))
    for level in sorted(levels, reverse=True):
        streams[f"clinks {level:+g} dB"] = lambda level=level: place_clips(
            bed, clips, rate, level, np.random.default_rng(seed))
    for gap in gaps:
        streams[f"pairs {gap:g} ms"] = lambda gap=gap: place_pairs(
            bed, clips, rate, gap, np.random.default_rng(seed))
    results: dict = {}
    for name, build in streams.items():
        audio, events = build()
        if events is not None and not events:
            logging.warning("%s: no clip fits, left out", name)
            continue
        for mode in MODES:
            for threshold in (None, *thresholds):
                began = real_time.time()
                got = player.play(name, audio, mode, threshold)
                triggers = got.pop("triggers")
                if events is None:
                    got |= {"false triggers": len(triggers),
                            "per hour": round(3600 * len(triggers) / got["seconds"], 1),
                            "by class": dict(Counter(t["class"] for t in triggers))}
                else:
                    count = (count_pairs if "classes" in events[0]
                             else count_impacts if events[0]["impact"] else count_clips)
                    got |= count(events, triggers)
                key = "as set" if threshold is None else f"{threshold:g}"
                results.setdefault(name, {}).setdefault(key, {})[mode] = got | {"triggers": triggers}
                logging.info("%s, %s, threshold %s: %d triggers, %.0f s", name, mode, key,
                             len(triggers), real_time.time() - began)
    return results


def verdict(results: dict, tolerance: float, floor: float) -> list[str]:
    """The rule, fixed before the run, at the thresholds as they are set.

    Two modes that both find nothing are equal, so the loudest clinks also have
    a floor of their own.
    """
    lines, good = [], True
    loudest = next((n for n, r in results.items() if "clinks" in r["as set"]["continuous"]), None)
    if loudest is None:
        return ["**No verdict**: no clinks were played."]
    got = results[loudest]["as set"]["continuous"]
    good = got["found"] >= floor * got["clinks"]
    lines.append(f"- {'pass' if good else 'FAIL'}: {loudest}: Continuous finds at least {floor:.0%} "
                 f"({got['found']} of {got['clinks']})")
    for name, by_threshold in results.items():
        cont, onset = by_threshold["as set"]["continuous"], by_threshold["as set"]["onset"]
        if name == "background":
            ok = cont["false triggers"] <= onset["false triggers"]
            text = f"false triggers {cont['false triggers']} against {onset['false triggers']}"
        elif "impacts" in cont:
            ok = cont["called a glass"] <= onset["called a glass"] + tolerance * cont["impacts"]
            text = f"{cont['called a glass']} against {onset['called a glass']} of {cont['impacts']} called a glass"
        elif "pairs" in cont:
            ok = cont["both"] >= onset["both"]
            text = f"both glasses found in {cont['both']} against {onset['both']} of {cont['pairs']}"
        else:
            ok = cont["found"] >= onset["found"] - tolerance * cont["clinks"]
            text = f"found {cont['found']} against {onset['found']} of {cont['clinks']}"
        good &= ok
        lines.append(f"- {'pass' if ok else 'FAIL'}: {name}: {text}")
    return [f"**Continuous {'passes' if good else 'does not pass'}** (Continuous against Onset):", "", *lines]


def report(results: dict, setup: dict, tolerance: float, floor: float) -> str:
    out = ["# Continuous against Onset in live detection", "", *verdict(results, tolerance, floor), ""]
    for name, by_threshold in results.items():
        first = next(iter(by_threshold.values()))["continuous"]
        columns = [k for k in first if k not in ("triggers", "outcome", "by class", "seconds", "windows")]
        out += [f"## {name}", "", "| Threshold | Mode | " + " | ".join(columns) + " |",
                "|---|---|" + "---|" * len(columns)]
        for key, modes in by_threshold.items():
            for mode, got in modes.items():
                out.append(f"| {key} | {mode} | " + " | ".join(str(got[c]) for c in columns) + " |")
        a, b = (by_threshold["as set"][m].get("outcome") for m in MODES)
        if a:
            only = [sum(x[i] == "found" != y[i] for i in x) for x, y in ((a, b), (b, a))]
            out += ["", f"Found only by Continuous: {only[0]}. Found only by Onset: {only[1]}."]
        out.append("")
    out += ["## Setup", "", "```json", json.dumps(setup, indent=1, default=str), "```", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default="cheers")
    ap.add_argument("--model", default="", help="model folder name; the active model when left out")
    ap.add_argument("--test-csv", type=Path, help="default: the project's frozen test")
    ap.add_argument("--background", type=Path, nargs="+", required=True)
    ap.add_argument("--impacts", type=Path, nargs="*", default=[], help="sounds that are not a glass")
    ap.add_argument("--minutes", type=float, default=30.0, help="longest background to use")
    ap.add_argument("--bed-dbfs", type=float, help="bring every background recording to this RMS level")
    ap.add_argument("--levels", type=float, nargs="*", default=[0, -10, -20])
    ap.add_argument("--gaps", type=float, nargs="*", default=[150, 300, 600])
    ap.add_argument("--thresholds", type=float, nargs="*", default=[0.5, 0.7, 0.8, 0.9, 0.95])
    ap.add_argument("--tolerance", type=float, default=0.02)
    ap.add_argument("--floor", type=float, default=0.9)
    ap.add_argument("--limit", type=int, help="at most this many clips, for a quick trial")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("sed").setLevel(logging.WARNING)
    if args.out.exists():
        ap.error(f"{args.out} already exists")

    player = Player(args.project, args.model)
    cfg, layout = player.config("continuous"), ProjectLayout(args.project)
    model_dir, rate = layout.model_dir(cfg.deploy.active_model), cfg.audio.record_sample_rate
    roles = cfg.class_roles(list(cfg.model.classes))
    rng = np.random.default_rng(args.seed)
    seen, sessions = seen_in_training(model_dir)
    files, left_out = unseen_files(args.background, seen, sessions)
    bed, bed_info = make_bed(files, rate, args.minutes * 60, rng, args.bed_dbfs)
    if len(bed) < 60 * rate:
        ap.error(f"only {len(bed) / rate:.0f} s of unseen background; at least 60 s is needed")
    tests = test_files(args.test_csv or layout.dataset_dir / "test.csv",
                       {c for c, r in roles.items() if r == "target"})
    clips, unreadable = load_clips(tests, rate, rng, args.limit)
    others, others_left_out = unseen_files(args.impacts, seen, sessions)
    impacts, _ = load_clips([(str(p), p.parent.name) for p in others], rate, rng, args.limit, impact=True)
    trained_on = [c["id"] for c in clips if c["id"] in seen]
    if not clips or trained_on:
        ap.error(f"{len(trained_on)} of {len(clips)} test clips were used in training" if clips else "no test clips")
    setup = {
        "model": model_dir.name, "window_s": cfg.features.window_seconds, "hop_ms": cfg.inference.hop_ms,
        "consecutive_frames": cfg.inference.consecutive_frames, "crop_jitter_ms": cfg.training.crop_jitter_ms,
        "thresholds as set": cfg.effective_thresholds(list(cfg.model.classes)),
        "negative_max": cfg.inference.negative_max, "margin": cfg.inference.margin_to_second_best,
        "background": bed_info | {"left out because the model saw them": left_out},
        "test files": len(tests), "strikes played": len(clips), "with a stored moment": sum(c["moment"] is not None for c in clips),
        "impacts": dict(Counter(c["class"] for c in impacts)) | {"left out because the model saw them": others_left_out},
        "unreadable": unreadable, "seed": args.seed, "tolerance": args.tolerance, "floor": args.floor,
    }
    logging.info("%s", json.dumps(setup, default=str))
    results = run(player, bed, clips, impacts, levels=args.levels, gaps=args.gaps,
                  thresholds=args.thresholds, seed=args.seed)
    args.out.mkdir(parents=True)
    (args.out / "results.json").write_text(json.dumps({"setup": setup, "results": results}, default=str))
    (args.out / "summary.md").write_text(report(results, setup, args.tolerance, args.floor), encoding="utf-8")
    print("\n".join(verdict(results, args.tolerance, args.floor)))


if __name__ == "__main__":
    main()

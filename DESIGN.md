# Design

Venue-specific sound event detection for interactive lighting: record real
target and background sounds, train per venue, calibrate for a false-fire
budget, run CPU inference on an edge PC that drives ArtNet/DMX.

| Document | Purpose |
| --- | --- |
| [README.md](README.md) | Overview. |
| [SETUP.md](SETUP.md) | Machine, audio and network setup. |
| [WORKFLOW.md](WORKFLOW.md) | Day-to-day commands, project creation to deployment. |
| [docs/training_guide.md](docs/training_guide.md) | Training design choices (classes, features, transfer, selection). |
| [docs/proposals.md](docs/proposals.md) | Open problems and proposed implementations. |

## Priorities

1. **False fires are the product failure.** One unit everywhere: **false fires
   per 1000 non-target clips** (background and near-miss clips). There is no
   per-hour metric.
2. **Transients are short and quiet.** Targets are ~0.2 s glass clinks, often
   high-frequency and low-level under music and speech. The model window is
   ~0.4 s so the event is not diluted.
3. **Train/serve parity.** Training, calibration, export and the runtime see the
   same channel, sample rate, window framing, features and decision rule.

## Stack

Python 3.11–3.12 with `uv`; Typer CLI (`sed`); Pydantic + TOML config;
PortAudio capture; PyTorch + Lightning training; ONNX → OpenVINO (FP16/INT8)
for the edge, with ONNX Runtime and the checkpoint as fallbacks; ZMQ + ArtNet
output. The edge needs no PyTorch.

## Data

- **Shared library, per-project selection.** Clips live in `data_library/`
  (`sounds/`, `mined/`, `derived/`, `pretraining/`) with JSON sidecars;
  projects select them through source rules and compose `train.csv`/`test.csv`.
- **Onset-triggered clips.** The recorder saves a clip around each detected
  transient and writes `onset_offset_s`. Augmented variants inherit it.
- **Multichannel.** The model is mono. Record with `--split`; mined clips are
  split automatically (`[mining] split_channels`). Compose trains on the split
  channel of each microphone that triggered, never on the multichannel
  original. An unsplit original contributes its triggering microphone.
- **Leakage unit = recording group.** Train/val is split per class by recording
  group, live at train time, seeded by `[dataset] split_seed` (independent of
  the training seed). Derived clips never enter val and leave train when their
  source is held out. Legacy augmented corpus folders (`_label/_session`) are
  derived variants of their raw session; if no raw version exists they stay raw.
- **Frozen test** is built separately from source rules marked `test`.

## Features

- Model window ~0.4 s. Training crops long clips so the onset sits
  `min(preroll, 30 % of window)` into the window — the geometry the onset-gated
  runtime scores.
- Tests run no onset detection (decided 2026-12-24). A test clip longer than the
  window is cut around the moment stored with it. Without a stored moment it is
  scored in windows from end to end, 50 ms apart, and the strongest one counts.
  Thresholds and calibration apply to tests as defined.
- Three independent stages: basis (mel or linear STFT), compression (`log`,
  `db`, `none`, `pcen`), normalization (`none`, z-score, min-max; global or per
  band; fixed by a checkpoint contract or fitted on the training split).
  PCEN runs on int32-scaled power.
- Fitted normalization is frozen into the bundle and inherited unchanged by
  fine-tunes.
- The EfficientAT AudioSet contract (32 kHz, 128 mel, fmax 15 kHz) is
  available but not preferred: glass identity lives in partials up to ~20 kHz.
  Prefer 44.1/48 kHz, fmax ~20 kHz, 5 ms hop, 192–256 mel or linear bins.

## Classes and decision

Every output has a role, from `[targets]`:

| Role | Behaviour |
| --- | --- |
| target | competes for the window and may fire |
| suppressor (e.g. `hardnegs`) | competes, never fires; when it wins, abstain |
| negative (`_negative`) | never competes; vetoes above `negative_max` |

Decision per window: the strongest non-negative class wins; it fires only if
it is a target, clears its threshold, beats the runner-up by
`margin_to_second_best`, and no negative exceeds its veto. Intensity is
metadata, not a class.

## Training and selection

- Objectives: `bce_logits` (default), `cross_entropy`, `asymmetric_focal` (ASL:
  per-polarity focusing + negative probability shift).
- Mixup labels mark presence: a target mixed with background is a target;
  `_negative` is 1 only when nothing else is present.
- **Checkpoint selection and early stopping share one metric**,
  `val/selection_score`: band-pAUC of macro recall (each firing class detected
  *and* named) against false fires per 1000 non-target val clips, with the full
  runtime decision applied, over the false-alarm range the val negatives can
  resolve. Fixed-0.9 recall/false-fire numbers are diagnostics only.
- Thresholds are calibrated after training against negative clips to a
  per-1000 budget.

## Runtime

```text
capture → ring buffer → window (at an onset, or every hop_ms) → resample
→ features → OpenVINO → per-mic pooling → arbiter → ZMQ/ArtNet
```

Two trigger modes. Onset (`onset_gating_enabled = true`, default) scores one
window per merged onset; the gate then caps recall (see `docs/proposals.md`).
Continuous (`false`) classifies every window, with no onset detection. It needs
a model trained with `crop_jitter_ms` above 0. Multi-mic pooling: `best`
(default for separated zones), `max`, `mean`, `single`.

## Avoided

AGC, runtime-adaptive thresholds, noise suppression (they move the train/live
distribution or destroy transients); loudness-only triggers; positive-heavy
training sets.

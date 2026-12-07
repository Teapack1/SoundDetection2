# SoundDetection2 - Agent Guidelines

This file states what the project is for, as defined by its owner. It is the
reference for judging any design or code change.

## 1. Purpose

SoundDetection2 is the ML part of an interactive feature in high-end bespoke
lighting installations. It detects specific target sounds in real time so the
installation can trigger a lighting effect. The lighting side (ArtNet/DMX
effects, fixtures) is out of scope for this repository except for the trigger
output.

- **Venues:** bars, clubs, hotel lobbies and similar places with people. There
  is high ambient noise: talking, music, cutlery, other glasses.
- **Hardware:** one or more microphones connected to an audio interface. An
  edge PC runs continuous CPU inference.
- **Target sounds:** very short one-shot events, for example glasses clinking
  (~0.2 s), a clap (~0.2 s) or a double clap (~0.4 s). The system must be able
  to tell apart 2–3 different-sounding glass clinks. Targets are mostly not
  human vocal sounds: they are miscellaneous one-shot transients across many
  frequency ranges, some quiet and high-frequency (thin glass).
- **Priorities:** detect targets reliably in a noisy venue, but avoiding false
  triggers matters even more. A lighting effect that fires on nothing ruins the
  installation. Inference runs continuously, so almost every analysed window is
  background audio.

## 2. The two jobs of the project

### Research tool

Find the best training recipe for noisy venues and varied one-shot sounds,
then use that recipe in production. Open research questions include:

- **Dataset construction:** which classes (targets, negatives, hard negatives),
  how many and in what proportions, how much to record vs. augment, and how to
  split train/validation/test without leakage.
- **Augmentation:** easy to use but reliable. Mixing a target with noise must
  never bury the target, because that teaches the model from mislabeled
  examples.
- **Audio features:** mel vs. linear spectrogram, low-frequency cut-off,
  resolution, hop, normalization, PCEN or others.
- **Model architecture:** mostly CNNs, but any approach that may work better is
  welcome. Pretrained, from scratch or custom. Each model has its own data and
  feature requirements; how far a pretrained model's input contract can be
  changed is itself a question.
- **Source data:** the library holds many 0.4 s clips at 44.1 kHz. Whether to
  keep using them or record new data (longer clips, another sample rate,
  continuous recordings) is open.
- **Hyperparameters, training and metrics:** metrics must show which model is
  better and where the research should go next.
- **Strategy:** full retrain per project vs. one base model fine-tuned per
  deployment; single model vs. multi-model setups (for example a light
  gatekeeper that pre-detects one-shot events, followed by an accurate
  classifier that runs only on candidates).

None of these are settled. Treat any earlier answer as a hypothesis that needs
evidence.

### Training and deployment

A shared sample library collects all recordings. A new project builds its
dataset from the library and records only the samples for its new trigger sound
(for example a new glass type). The model is retrained or adapted, exported to
OpenVINO or another portable, efficient format, and copied to the edge PC.

## 3. Rules

- **False triggers come first.** Prefer a design that misses an occasional
  event over one that fires on background audio. Measure false triggers on real
  venue negative audio before calling a model ready.
- **Do not bury targets in augmentation.** Noise mixing must keep quiet,
  short targets audible in their own frequency range.
- **No swallowed exceptions.** Never silently swallow audio-processing errors
  or substitute dummy data.
- **Documentation is not a requirement.** `DESIGN.md`, `README.md`,
  `WORKFLOW.md`, `docs/`, `research_notes/`, `reports/`, code comments and UI
  help texts describe past decisions and the implementation as it was when
  written. Much of it was written by AI agents and may be outdated or wrong.
  Verify claims in the code. When documentation conflicts with this file, this
  file wins.

## 4. Tooling and commands

- **Environment manager:** `uv`.
- **CLI:** `sed` (for example `uv run sed train`, `uv run sed record`,
  `uv run sed dataset ...`). Under `uv run`, `sed` is this project's CLI, not
  GNU sed: use `head`, `grep` or a Python one-liner in shell pipes.
- **Web UIs:** `uv run sed dataset inspect --project <id> --serve` (dataset and
  training, port 8765); `uv run sed record --serve --project <id>` (recording
  console, port 8790).
- **Tests:** `uv run pytest`.
- **Lint and format:** `uv run ruff check .` / `uv run ruff format .`.

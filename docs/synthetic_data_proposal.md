# Synthetic training data generator — proposal

Goal: from **low hundreds of raw event recordings per class** plus reusable
background and room material, generate an effectively unlimited stream of
realistic, correctly labelled training windows — positives *and* hard
negatives — for the glass-clink (`cheers`) and double-clap (`doubleclap`)
detectors, without giving up the ultra-low false-positive requirement.

Scope: the generator lives in SoundDetection2 (it reuses the transient-aware
mixing in `sed.data.augment` and the window framing in
`sed.data.training_window`). It can also export class folders in the legacy
`soundDetection` layout, so the project being recorded now can use it.

---

## 0. Summary

1. **Split the problem into two kinds of variety.**
   *Source variety* (which glass, fill, grip, force; which person, clap style)
   can only come from recordings. *Condition variety* (room, distance, mic
   position, background, level, timing, interfering sounds) can be simulated.
   Spend recording time on source variety; let the generator produce the
   conditions.
2. **Record "ingredients", not finished training clips.** Clean, longer
   (≈1.5 s), close-mic event recordings with metadata; separate long
   background beds; measured room impulse responses (RIRs) from the recording
   rooms and, above all, from the venue with the installation mics.
3. **Generate by composition.** An event bank, a spatializer (RIR, distance,
   air absorption, mic EQ), a scene composer (background bed, target,
   distractor events, level model) and a windower that writes exact onset
   labels. It runs in two modes: **online** (fresh mixes every batch, the
   default for training) and **offline** (rendered and reviewable, for the
   inspect UI, reproducible evaluation and legacy export).
4. **Negatives go through the same pipeline as positives.** Every transform
   applied to a target is applied with the same distribution to negatives. The
   generator also *synthesises hard negatives* (single and triple claps, slow
   double claps, a spoon on a single glass…). Without this symmetry the model
   learns to detect "synthetic-ness" and the FP rate gets worse, not better.
5. **Judge only on real audio.** Synthetic data is for training. Thresholds
   and acceptance are measured on real held-out recordings and real venue
   negatives (FP per 1000 clips), as today.

---

## 1. Where we are

| | soundDetection (now) | SoundDetection2 (now) |
|---|---|---|
| capture | `rec.py`, per-mic 0.4 s clips (17536 samples @ 44.1 kHz), random pre-roll per class | `sed record`, sidecar with onset, configurable `--record-seconds` |
| augmentation | `combine.py`: overlay one noise file from sample 0, no level control | offline overlay: pitch shift ±2 st + transient-aware negative overlay at SNR 0–20 dB, mask-score rejection, ~2 copies per source |
| variation axes covered | background only | background, pitch, level vs background |
| not covered | room, distance, mic coloration, timing, distractors, damping, event composition | room, distance, mic coloration, distractors, damping, composition; fixed copies every epoch (see `proposals.md` §2) |

### Measured on the current raw recordings (Oct 13 2026)

Script run over `soundDetection/audio/` (~2,800 per-mic files):

| measurement | value | consequence |
|---|---|---|
| double clap inter-onset interval (1392/1832 files with two clear peaks) | p5 0.21 s · median 0.245 s · p95 0.28 s | clap pairs can be **composed from single claps** with a known IOI distribution; draw from 0.17–0.33 s to widen it a little |
| 2nd clap level − 1st clap level | p5 −9 dB · median +1 dB · p95 +12 dB | level ratio parameter for the composer |
| clink level 30 ms before the clip ends, relative to its peak | median −10 dB (ikea), −18…−20 dB (riedel, veloce); ≥ 99 % of clips above −30 dB | **0.4 s clips cut off the glass ringing.** They cannot be shifted in time or reverberated without an audible truncation edge, so source recordings must be longer |
| dominant clink frequency (above 500 Hz, p10/p50/p90) | ikea 780/2030/2420 Hz · riedel wine 670/1520/4510 Hz · veloce 500/980/4470 Hz | glass types overlap in pitch. Pitch shift is safe for a single `cheers` class but label-corrupting if glass types become separate classes; keep it to ±0.5 st then |
| clink peak level | median −31…−34 dBFS | plenty of headroom; there is room for level augmentation in both directions |

---

## 2. What data is needed

The generator multiplies *conditions*. It cannot invent a glass or a clapping
style it has never heard. The amounts below are the minimum that keeps source
variety honest; more sessions with more people help more than more takes of
the same thing.

### 2.1 Target event sources (the "low hundreds")

Recorded **close** (one mic at 0.3–0.5 m, the same mic model as the venue)
**plus** the usual room mics at the same time, in the **driest** room
available (r2: sofa, curtains, carpet). The close mic gives near-dry sources
for convolution. The room mics give paired real-reverberant versions of the
same hit, used to validate the spatializer (§5.1).

| class | what | amount | variation to cover |
|---|---|---|---|
| `cheers` | real two-glass clinks per pairing (6 pairings of ikea / riedel / veloce) | 30–50 per pairing → **200–300** | fill (empty / serving / full / mixed) · grip (stem / bowl) · force (soft / normal / firm) · contact (rim–rim, bowl–bowl, rim–bowl) · ≥ 2 people |
| `cheers` | 3–4 glasses at once | 20–30 | mixed types and fills |
| `cheers` | other glasses (champagne flutes, tumblers, the venue's own glassware) | 20–40 per type | **the venue glassware is the most valuable source**: borrow a box |
| `doubleclap` | **single** claps (the composer builds the pairs) | 40–60 per person × ≥ 4 people → **200+** | flat / cupped / fingers-on-palm · soft / normal / loud · incl. the soft "client" clapper |
| `doubleclap` | real double claps | 100–200 | used to fit and **validate** the composer (IOI, level ratio, 2nd-clap coloration). The ~1,400 existing doubleclap files already give this, plus ~2,800 single claps by splitting them |

**Recording protocol changes (cheap, and should happen now, while recording is under way):**

- **Clip length ≥ 1.5 s, pre-roll ≥ 0.2 s** for source material. Glass rings
  for well over 0.4 s (see §1). `sed record --record-seconds 1.5` already
  supports this; `rec.py` needs a `-l` option (it hard-codes
  `TARGET_SAMPLES = 17536`). The training window is cut later by the
  generator, so the clip length does not need to match the model.
- One event per clip, **silence between events** (≥ 2 s, already the rule).
  An event recorded over the tail of the previous one cannot be reused.
- Metadata per clip, in the folder name or sidecar: glass pair, fill, grip,
  force, person, clap style, room, mic position. The composer uses it to
  balance draws and to keep composed pairs consistent (both claps of a double
  clap come from the same person and session).
- Keep the taped gain. With the same gain everywhere, recorded levels map to
  physical loudness, and the composer can use a **physical level model**
  instead of arbitrary SNR draws (§4.4).

### 2.2 Hard-negative event sources

These decide the false triggers. They go into the bank exactly like targets,
so they receive the same rooms, distances and backgrounds. Record them close-mic,
1.5 s, as in 2.1.

| family | events | amount |
|---|---|---|
| clink-like | spoon tapping a glass, glass set down on a table, bottle against a glass, ice in a glass, cutlery on a plate, plate stacking, spoon in a cup, mugs, keys, coins | 20–40 each → **250–400** |
| clap-like | single claps (shared with 2.1), finger snaps, slaps on table or thigh, knocks and double knocks, a door or drawer closing, footsteps on a hard floor, a dropped object | 20–40 each → **200–300** |
| voice | "cheers" / "na zdraví" without a clink, laughter, cough | 5–10 min |

Optional public material for more source variety (all must be screened by ear
or with the current model, because AudioSet-style "glass" and "clink" labels
include real toasts):

- **FSD50K** (Freesound, CC licences, 44.1 kHz mono): AudioSet-ontology
  classes for cutlery, dishes, knock, finger snapping, clapping, door, glass.
  Keep the per-clip licence; some require attribution.
- Check sample rate and licence per set. Sources below 44.1 kHz leave the
  16–22 kHz band empty, which becomes a class cue (`proposals.md` §4, "mixed
  sample rates"). ESC-50 is 44.1 kHz but non-commercial (CC BY-NC), so it is
  not usable for a client model.

### 2.3 Background beds

Continuous recordings with the project mics, **≥ 10–15 min each**, never
chopped into 0.4 s pieces at record time (the generator draws random offsets,
so a 15 min bed gives ~2,000 non-overlapping windows and many more
overlapping ones).

| bed | why | total |
|---|---|---|
| **venue at opening hours** with the installation mics | the real negative domain: music through the venue PA, crowd, bar work | as much as possible (hours). Must be **cleaned** of real toasts and claps (mine with the current model, review hits) before it can be used as a bed under positives |
| bar music played through a speaker in the recording rooms | music recorded through a room and a mic, not a digital file: the room and mic coloration matter | 30–60 min, several genres |
| crowd babble, 2–6 people | | 30 min |
| kitchen / bar: dishwasher, ice machine, glass washer, extractor hood | | 20 min |
| quiet room tone per room | the lower end of the level distribution | 5 min per room |

### 2.4 Room and venue impulse responses

This is the single most valuable addition. With a measured RIR, a close-mic
clink recorded at home sounds as if it happened at a given table in the venue,
picked up by a given fixture mic.

- **Method:** exponential sine sweep (Farina), 20 Hz–22 kHz, 5–10 s, played
  from a small full-range speaker at head and table height and recorded on
  all installation mics at once. Deconvolution gives one RIR per
  (speaker position, mic). A clap or balloon pop works as a rough fallback.
- **Venue:** 6–10 speaker positions (bar, tables, standing area) × all fixture
  mics → 25–40 RIRs in ~30 minutes, ideally before opening.
- **Recording rooms r1–r3:** 4–6 positions each. Each measurement is also used
  to validate the spatializer against the paired real recordings (§5.1).
- **Synthetic rooms:** shoebox image-source simulation (e.g. pyroomacoustics)
  with bar-like sizes and RT60 0.3–1.2 s, as a large supply of extra rooms.
  Real RIRs stay the majority.
- **Public RIRs** (OpenAIR, BUT ReverbDB, ACE…): only those ≥ 44.1 kHz.
  Check the licence and sample rate per set.
- **Mic and device response (optional):** device impulse response (DIR)
  augmentation is the current best practice for robustness to recording
  devices in DCASE scene classification, and it helps when pretraining-corpus
  audio from other mics is mixed in. Low priority while all project audio uses
  the venue mics.

### 2.5 What can be reused today

| existing material | role in the bank |
|---|---|
| `doubleclap_r1/r2` (~1,800 files) | IOI and level statistics; split into ~2,800 single claps (cut at the midpoint between the two peaks, 5 ms fades); real double claps for validation |
| `cheers_*` (~1,000 files, 0.4 s) | usable as **un-spatialized** positives for the generic transforms (gain, bed, distractors). Not usable for RIR convolution or time shifting (truncated tails) |
| per-mic copies of the same hit | the loudest mic ≈ the driest source; the others are real spatial variants for validation |
| SoundDetection2 corpus negatives and `_negative` role clips | distractor and bed pool after a sample-rate and duplicate check (`proposals.md` §4) |

---

## 3. Architecture

```
 recordings ──► EVENT BANK ──────┐
 (close-mic, 1.5 s, metadata)    │  trimmed events + analysis
                                 ▼  (onset, band energy, decay, group, licence)
                        ┌─────────────────┐
                        │ EVENT VARIATION │  gain · damping · ±pitch · clap composer
                        └────────┬────────┘  (glass modal resynthesis, later)
 RIR bank ─────────────► ┌───────▼────────┐
 (venue, rooms, shoebox) │  SPATIALIZER   │  RIR convolution · distance gain ·
                         └───────┬────────┘  air absorption · mic EQ
 bed bank ─────────────► ┌───────▼────────┐
 (long continuous)       │ SCENE COMPOSER │  bed + event(s) + distractor(s),
 distractor events ────► │                │  physical or band-SNR levels
                         └───────┬────────┘
                         ┌───────▼────────┐
                         │   WINDOWER     │  lead-in draw → 0.4 s window,
                         └───────┬────────┘  label from known onsets, QC
                    ┌────────────┴────────────┐
             online sampler              offline renderer
          (SedDataset, per batch)   (derived library + sidecars, inspect UI,
                                     legacy class-folder export, eval scenes)
```

Every rendered window carries a **recipe**: all source IDs (event, bed, RIR,
distractors), every drawn parameter and the seed. The recipe makes any window
reproducible, gives leakage control (§6) and lets the inspect UI show why a
window looks the way it does.

---

## 4. How generation works

### 4.1 Event bank

`sed synth bank build` scans the source rules and, per clip:

1. Finds the onset (reuse `augment._locate_transient_frame`, i.e. band-ramped
   flux) and the event end, where the band envelope reaches the noise floor
   plus 3 dB or −60 dB from peak.
2. Trims to [onset − 20 ms, end] with short fades. Optionally gates the tail
   below the floor, so later gain-up does not lift the recording's own room
   noise.
3. Stores the analysis: peak and band levels (the `_active_transient_bands`
   bands), decay time, a dryness estimate (early-to-late energy ratio), native
   sample rate, split group, licence and metadata tags.
4. Rejects clips whose native rate is < 2 × model `fmax`, clips with clipping,
   and clips with a second onset inside the event (a double hit).

Hard failures are reported per file, never skipped silently (AGENTS.md:
no swallowed exceptions).

### 4.2 Event variation

Generic (all event classes, targets and negatives alike):

| transform | range | note |
|---|---|---|
| gain | from the level model (4.4) | |
| extra damping | multiply after the onset by `exp(−α·t)`, α ∈ [0, 25] s⁻¹ | approximates a hand on the bowl (shorter ringing). Can only shorten, never lengthen |
| pitch | `cheers` ±1 st for a single class, ±0.5 st with per-glass classes · claps ±1 st | phase-vocoder artefacts must also appear on negatives (§6) |
| time-stretch | none on glass (it changes the decay-to-pitch relation unnaturally); ±5 % on claps | |

**Clap composer** (phase 1; simple and well supported by the data):

- `doubleclap` = single clap A, then single clap B from **the same person and
  session group** after an IOI drawn from the measured distribution (widened
  to 0.17–0.33 s), with B's level offset drawn from −9…+12 dB. Both claps get
  the **same** RIR, distance and position.
- Hard negatives from the same composer:
  - a single clap at a random position in the window
  - a triple clap (IOI ~0.2–0.3 s)
  - a **slow double clap** (IOI 0.45–0.9 s: the window only sees one clap)
  - a clap followed by a knock, slap or snap at a double-clap IOI
  - two claps from **different** positions or people at a double-clap IOI
    (decide with the client whether that counts as a target)
  - an applause burst (Poisson train of 5–20 claps from several people)

**Glass modal resynthesis** (phase 3; research, needs validation before it
enters training):

- Analyse each close-mic clink into damped sinusoids (frequency, decay,
  amplitude) plus a residual impact click (high-resolution subspace or
  sinusoidal-model fitting, e.g. the SAMPLE method), per glass.
- Vary physically: fill level lowers the mode frequencies (French 1983;
  Jundt et al. 2006); grip changes damping per mode; contact point changes
  mode amplitudes; liquid splits mode doublets, which produces audible beating.
- **Contrastive negatives:** modes of **one** glass plus a **metal** click =
  spoon on glass, versus modes of **two** glasses plus a glass click = toast.
  This is exactly the distinction the model has to learn, and recordings of
  it are scarce.
- Risk: resynthesis is an approximation, and the model may learn its
  artefacts. Gate this behind the real-vs-synthetic check (§7) and the
  ablation; it ships only if real-test recall improves at a fixed FP budget.

### 4.3 Spatializer

1. Pick an RIR from the RIR bank (venue RIRs weighted up when training a
   venue model). Normalise the direct path to unit gain.
2. Distance d ∈ [0.5, 6] m (log-uniform): direct-path gain −20·log10(d/d₀),
   d₀ = close-mic distance. Air absorption: a frequency-dependent low-pass that
   grows with d (ISO 9613-1: roughly 1 dB at 10 kHz and 2–3 dB at 20 kHz over
   6 m, depending on humidity). Small, but it is the band that carries the
   glass overtones.
3. When RIRs carry a measured source distance, pick the RIR first and derive
   d from it, so the direct-to-reverberant ratio stays physically consistent.
4. Convolve with an FFT (1.5 s event × ≤ 1.2 s RIR: well under 1 ms of CPU).
5. Mic and placement colour: random low/high shelf ±4 dB plus one peak
   (FilterAugment-style), and with probability p a device IR.

Already-reverberant sources (the room-mic copies, the existing 0.4 s clips) get
`rir_prob` near 0, or only short and dry RIRs, so reverb does not pile up.

### 4.4 Scene composer and level model

A scene is a bed, the main event, 0–2 distractor events and their
placements. Two level models:

- **Physical (preferred once gain is taped everywhere):** the event's level is
  its recorded close-mic level (drawn from the bank, so force variation is
  real) times the spatializer's distance gain. The bed is used at its recorded
  level ± 6 dB (crowd density). SNR is then a *result*, not a parameter, and
  it matches what the venue mic actually sees, including the `min_dbfs` gate.
- **Band-SNR (fallback for un-calibrated material):** as the current overlay.
  SNR in the target's active band over the transient window
  (`augment.masking_score_details`), with per-class floors. Keep the existing
  rule: **never bury a quiet high-frequency clink** under dense noise. QC (4.6)
  rejects mixes below the class floor.

Distractors: with probability ~0.3 a hard-negative event is placed at an
offset of −150…+150 ms from the target (cutlery just before a clink, a knock
between two claps). This teaches "a clink is present despite other
transients", and the same composer produces negative-only scenes with
distractors and no target.

### 4.5 Windower and labels

The generator knows every onset exactly, so the labels need no detector. The
window must look like what the runtime will score:

- Draw the target's lead-in from the distribution the runtime produces:
  the onset-gate timing error when gating is on, uniform over the hop when
  sliding. This replaces the record-time random pre-roll (`-p 0-0.05`,
  `0-0.1`), which can then be removed from the source recordings.
- Negatives and distractors use the **same** lead-in distribution, so
  position is not a class cue.
- Labels follow the presence semantics already in training: a target counts
  if its onset is inside the window and ≥ X ms of the event fit (doubleclap:
  **both** onsets inside).
- Long-scene mode: render 10–60 s scenes with an event list. These train the
  same way (window sampling) and are the test harness for onset-gate recall
  and FP per 1000 windows (`proposals.md` §1 acceptance test: inject held-out
  clinks into continuous venue audio).

### 4.6 Quality control

Per window: no clipping (peak guard); the target's band-SNR is above the class
floor; the native-rate check passed; no NaN or silence. Rejections are counted
per reason and reported per run.

Per batch (offline render, or a sampled online epoch): the level, band-energy
and lead-in distributions of synthetic vs real windows, per class, shown in the
inspect UI next to the mix maps the overlay pipeline already draws.

---

## 5. Validation of the generator itself

### 5.1 Paired recordings

The close-mic and room-mic copies of the same hit, plus the RIR measured from
that position to that room mic, allow a direct check:
`spatialize(close-mic hit, RIR) ≈ room-mic hit`. Compare the band-energy decay
and the model embedding distance. This checks the spatializer without any
training.

### 5.2 Real-vs-synthetic separability (C2ST)

Train a small classifier to tell real from synthetic windows of the **same
class**. AUC near 0.5 means the generator leaves no easy cue. A high AUC points
at the cue (bandwidth, noise floor, tail truncation, pitch-shift smearing)
through the classifier's errors and saliency. Complement with Fréchet Audio
Distance per class, using an embedding model that runs at 44.1 kHz or above
(or the project's own encoder).

### 5.3 The only acceptance that counts: training ablation

Same `split_seed`, three training seeds each:

| arm | train data |
|---|---|
| A | real only (today) |
| B | real + current offline overlay |
| C | real + generator, synthetic fraction 0.5 |
| D | generator only (measures the domain gap) |
| E | C, then the last N epochs on real only |

Metrics on **real** held-out data only: recall at 1/1000 FP on held-out venue
negatives, `val/selection_score`, and onset-gate recall on long scenes. A
learning curve over the synthetic multiplier (1×, 5×, 20×, 50× the source
count) shows where the gain saturates. Expect saturation where condition
variety stops being the bottleneck and source variety takes over.

Literature context: Scaper-style synthetic soundscapes (URBAN-SED, DESED for
DCASE Task 4) are the standard way to get strongly labelled SED data, but
synthetic-only evaluation does not fully predict real-world behaviour (Serizel
et al. 2020). That is why every claim here is measured on real recordings.
On-the-fly remixing consistently beats fixed pre-rendered mixtures in source
separation (Wavesplit "dynamic mixing", ~1–1.5 dB). That supports online mode
as the default.

---

## 6. Rules that protect the false-positive rate

| risk | what the model would learn | rule |
|---|---|---|
| only positives are synthetic | "processed audio = target" | symmetric processing: negatives get the same RIR, EQ, pitch, gain and bed distributions. Synthetic fraction per class equal |
| beds only under positives | "music present = target" | the same bed pool and probability for every class |
| fixed onset position | "transient at 20 ms = target" | the same lead-in distribution for all classes (4.5) |
| level mismatch | "loud = target" | physical level model, or matched level distributions checked in QC |
| bandwidth mismatch | "energy above 16 kHz = target" | native-rate gate (4.1); optional random low-pass applied to *all* classes |
| tail truncation | "abrupt end = target" | ≥ 1.5 s sources; 0.4 s legacy clips are never time-shifted or convolved |
| pitch-shift or resynthesis artefacts | "smeared phase = target" | apply to negatives at the same rate; C2ST check (5.2) |
| leakage | inflated val/test | below |

**Leakage.** A synthetic window inherits the split groups of **every** source
it used: event, bed, RIR and distractors. A window is train-only if all of
them are train-side. Val and test never contain synthetic windows; they are
real recordings (as today: composition-only splits, the `holdout` tag).
Hold out at least one **room/RIR set** and one **bed set** as well, so
validation measures generalisation to unseen rooms and not memorised reverb.

---

## 7. Integration in SoundDetection2

### 7.1 Config sketch

```toml
[synth]
enabled = true
mode = "online"              # online | offline
synthetic_fraction = 0.5     # share of train windows per epoch
seed = 42

[synth.banks]                # each is a list of source-rule filters (rule_catalog vocabulary)
events = [{ label = "cheers_src*" }, { label = "clap_single*" }, { label = "neg_*" }]
beds   = [{ label = "bed_*" }]
rirs   = [{ category = "rir", room = "venue" }, { category = "rir", room = "r*" }]

[synth.spatial]
rir_prob = 0.8
distance_m = [0.5, 6.0]
air_absorption = true
eq_db = 4.0
venue_rir_weight = 3.0

[synth.scene]
level_model = "physical"     # physical | band_snr
band_snr_db = [-5.0, 25.0]   # band_snr only
bed_prob = 0.9
bed_gain_db = [-6.0, 6.0]
distractor_prob = 0.3
distractor_offset_ms = [-150, 150]

[synth.classes.cheers]
damping_per_s = [0.0, 25.0]
pitch_semitones = [-1.0, 1.0]

[synth.classes.doubleclap]
compose = "pair"
source_labels = ["clap_single*"]
ioi_s = [0.17, 0.33]
second_gain_db = [-9.0, 12.0]
same_group = true

[synth.generated_negatives]  # weights relative to one target window
clap_single = 1.0
clap_triple = 0.3
clap_slow_double = 0.3
clap_plus_other = 0.3
applause = 0.1
```

### 7.2 Code layout

| module | content | reuses |
|---|---|---|
| `sed/synth/bank.py` | event/bed/RIR banks, analysis cache (`_synth_index.jsonl`, like the pretraining corpus index; one root `resolve()`, no per-clip resolve) | `library`, `source_filters`, `training_window` |
| `sed/synth/variation.py` | gain, damping, pitch, clap composer, generated negatives | `augment.apply_pitch_shift` |
| `sed/synth/spatial.py` | RIR convolution, distance, air absorption, EQ | — |
| `sed/synth/scene.py` | composer, level models, QC | `augment.masking_score_details`, `_active_transient_bands` |
| `sed/synth/window.py` | lead-in draw, labels, recipe | `training_window.load_training_window` framing |
| `sed/synth/rir_measure.py` | sweep generation and deconvolution for `sed synth measure-rir` | `RecordEngine` multichannel capture |
| `SedDataset` | online sampler: train split only; RNG from `(seed, worker, epoch)`; per-worker LRU cache of decoded beds and RIRs | merges `proposals.md` §2 (online augmentation) into this |

### 7.3 CLI

```bash
uv run sed synth bank build                     # analyse sources, report rejects
uv run sed synth measure-rir --positions 8      # play sweeps, record all mics, deconvolve
uv run sed synth render --n 2000 --preview      # offline batch into derived/, view in inspect UI
uv run sed synth render --scenes 30 --len 60s   # long scenes for onset-gate / FP tests
uv run sed synth export --layout legacy --out ../soundDetection/dataset/synth_v1
uv run sed synth check                          # C2ST + distribution report
```

`export --layout legacy` writes 0.4 s, 44.1 kHz, 16-bit class folders
(`cheers/`, `doubleclap/`, `-synth_neg/`) with the legacy pre-roll
conventions, so `convertToSpec.py` → `train.py` works unchanged.

### 7.4 Cost

Online: one window is a bank read from cache, two or three FFT convolutions and
a mix, about 2–5 ms on CPU. With 4–8 workers that is > 1,000 windows/s, which
exceeds what the 2 GB GPU consumes. Offline: a 0.4 s window is 35 KB, so 100k
windows ≈ 3.5 GB; render offline only for review, evaluation and legacy export.

---

## 8. Phases

| phase | content | depends on |
|---|---|---|
| **0 — now, during recording** | longer source clips (≥ 1.5 s, `rec.py -l`); close mic + room mics; metadata in names; long beds; sweep RIRs in r1–r3 and **at the venue** | nothing; costs only recording-session time |
| 1 | event bank, spatializer, physical/band-SNR composer, clap composer, generated clap negatives, windower, offline render + legacy export, QC report | phase 0 material (works with existing claps right away) |
| 2 | online sampler in `SedDataset` (replaces `proposals.md` §2), synthetic-fraction schedule, ablation A–E | 1 |
| 3 | glass modal analysis/resynthesis, contrastive spoon-on-glass negatives, C2ST gate | 1, close-mic glass recordings |
| 4 (optional) | text-to-audio models (e.g. Stable Audio Open, 44.1 kHz) only for **bed and distractor diversity**, never for targets; check the licence (Stability community licence) and run C2ST first | 2 |

---

## 9. Decisions needed

1. Is a double clap by **two different people** (one clap each, close in time)
   a target or a negative?
2. Will glass types stay one `cheers` class? Per-glass classes limit pitch
   variation to ±0.5 st and make glass modal synthesis more delicate.
3. Can we get an hour at the venue for the sweep RIRs and a box of the venue's
   glassware? Together these probably matter more than any other single item
   here.
4. Where should the generator live for the legacy project: export-only
   (proposed), or a port of the online sampler to the Keras pipeline?

---

## References

- Salamon et al., *Scaper: A library for soundscape synthesis and
  augmentation*, WASPAA 2017 — <https://par.nsf.gov/biblio/10074705>
- Serizel, Turpault, Shah, Salamon, *Sound event detection in synthetic
  domestic environments*, ICASSP 2020 —
  <https://research.adobe.com/publication/sound-event-detection-in-synthetic-domestic-environments>
- DCASE 2023 Task 4, *SED with weak labels and synthetic soundscapes* —
  <https://dcase.community/challenge2023/task-sound-event-detection-with-weak-labels-and-synthetic-soundscapes>
- Morocutti, Schmid, Koutini, Widmer, *Device-Robust Acoustic Scene
  Classification via Impulse Response Augmentation*, EUSIPCO 2023 —
  <https://arxiv.org/abs/2305.07499>
- Zeghidour & Grangier, *Wavesplit* (dynamic mixing) —
  <https://arxiv.org/abs/2002.08933>; gains summarised in SepFormer —
  <https://arxiv.org/pdf/2010.13154>
- Farina, swept-sine RIR measurement (AES 2000; improvements AES 122, 2007) —
  <https://angelofarina.it/Public/papers/226-AES122.pdf>; pyfar tutorial —
  <https://pyfar-gallery.readthedocs.io/en/main/gallery/no_binder/impulse_response_measurement.html>
- Peltola, Erkut, Cook, Välimäki, *Synthesis of hand clapping sounds*, IEEE
  TASLP 15(3), 2007; Jylhä & Erkut, DAFx-08 —
  <https://www.dafx.de/paper-archive/2008/papers/dafx08_52.pdf>
- SAMPLE modal parameter estimation — <https://pypi.org/project/lim-sample/1.4.0/>
- French, *In vino veritas: a study of wineglass acoustics*, Am. J. Phys. 51
  (1983); Jundt et al., *Vibrational modes of partly filled wine glasses*,
  JASA 2006 — <https://www.phys.unsw.edu.au/music/people/publications/Jundtetal2006.pdf>
- FSD50K — <https://zenodo.org/records/4060432>, <https://arxiv.org/abs/2010.00475>
- Stable Audio Open 1.0 — <https://huggingface.co/stabilityai/stable-audio-open-1.0>

# Proposals

Open problems with a concrete implementation plan each. Ordered by expected
impact on "detect quiet clinks, never fire falsely".

---

## 1. Onset gate is the recall ceiling (review point E)

**Since 2026-12-26 the gate can be switched off** (`onset_gating_enabled = false`:
every window is classified, 50 ms hop). It stays on by default, because the
active cheers model was trained without crop jitter and gives more false
triggers without the gate.

Measured with `experiments/live_check` and a 0.4 s model trained with crop
jitter: with the gate 119 of 145 clinks found, without it 144. All misses had an
earlier onset within 0.5 s before the clink, which swallowed it (cause 1).

With `onset_gating_enabled`, the model only scores windows the gate emits, so a
clink the gate drops is a guaranteed miss. Synthetic test (128 BPM kick + hi-hat
bed, −40 dBFS clinks, current detector): **clink recall at the gate 0.19** with
the 500 ms runtime merge, **0.49** with a 50 ms merge, **0.55** with 50 ms plus
flux restricted to ≥ 2 kHz. Indicative only; measure on venue audio.

Causes, in order of impact:

1. **Merge window.** The runtime reuses `onset.cross_channel_merge_ms`
   (default 500 ms) as a global cooldown (`infer.py`, `OnsetMerger`). Beats
   consume it, so clinks after a kick are dropped.
2. **Full-band flux.** `StreamingSuperflux` averages flux over 64 mel bands
   0–16 kHz; kick/bass flux dominates and raises the MAD threshold above
   narrow high-band glass onsets.
3. **Frame geometry.** `n_fft` = hop = 32 ms: no overlap, Hann tapering
   attenuates transients that land on a frame edge.
4. **Level-dependent flux.** `log1p(|X|)` is linear for quiet bins, so quiet
   rooms and quiet clinks behave differently from loud ones; `min_flux` is
   not scale-invariant.

Implementation:

| change | where | detail |
|---|---|---|
| `[inference] onset_merge_ms = 40` | `config.InferenceCfg`, `infer.py`, `onset_scan.py` | runtime/offline merge only dedups one physical event across mics (sound travels ~14 m in 40 ms); `cross_channel_merge_ms` stays a recording setting |
| `[onset] flux_fmin_hz = 1500` (+ optional low-band detector OR'd in for claps) | `StreamingSuperflux` mel bank | same ramp idea as `augment._locate_transient_frame` |
| `[onset] frame_ms = 32`, `hop_ms = 8` | `StreamingSuperflux._frame` | 75 % overlap; refractory 60 ms |
| `log(1 + 1000·|X|)` compression | `StreamingSuperflux.process_block` | min_flux re-calibrated by Auto-calibrate |
| dense parallel path | `RealtimeInference._loop` | also score sliding windows every 100 ms with single-window decisions; fire on local maxima (±1 hop); shared refractory. ~10 inferences/s/mic is a few % of one core for mn04 / clink-v2 |

Acceptance: `sed evaluate onset-gate` extended with injected held-out clean
clinks into continuous venue recordings → gate recall per band-SNR bin ≥ 0.95
at the quietest SNR the venue needs, scored windows/min reported.

---

## 2. Online augmentation (review §2)

Today all augmentation is offline: 2–5 fixed copies per clip, identical every
epoch, no gain/time/EQ variation. Proposal: keep offline recipes for
inspection and special cases, make training-time augmentation the default
source of variety.

`[augmentation.online]` (train split only; val/test untouched):

| key | default | meaning |
|---|---|---|
| `enabled` | true | |
| `background_prob` | 0.8 | mix a training negative under target/suppressor clips |
| `band_snr_db` | [-5, 20] | SNR measured in the target's active band (≈ 2–16 kHz) over the transient window — not broadband |
| `gain_db` | [-12, 6] | whole-window gain (level invariance) |
| `shift_ms` | [-30, 30] | jitter around the onset lead-in (matches gate timing error) |
| `eq_prob`, `eq_db` | 0.5, 6 | random low/high shelf + one peak (mic/room coloration, FilterAugment) |
| `rir_prob` | 0.0 | optional room impulse responses |
| `pitch_semitones` | 0 (stage 2), ±1 (stage 1) | |

Implementation:

1. `SedDataModule.setup` passes the **train-side** negative-role rows to the
   train `SedDataset` as the background pool (never val/test rows, so no
   leakage).
2. `load_training_window(..., lead_in_s + shift)` gives the jittered window;
   backgrounds load through the same function (same channel/rate/framing).
3. Mixing in the waveform domain before feature extraction:
   `scale = band_rms(target) / (band_rms(bg) · 10^(snr/20))`, band RMS from a
   cached mel-power of the transient window (`augment._active_transient_bands`
   gives the bands). Peak-guard only when |x| > 1.
4. Negative clips get background-on-background mixing at random relative gain;
   labels never change (presence semantics, same as mixup).
5. RNG: `worker_init_fn` seeds from `(training.seed, worker_id, epoch)`;
   per-worker LRU cache (~2000 background windows).
6. Offline `samples_per_source` defaults to 1 once online is on.

Acceptance: A/B on the same `split_seed`, 3 training seeds each; compare
`val/selection_score` and frozen-test recall at 1/1000.

---

## 3. Margin gate vs sibling classes (review §2)

`margin_to_second_best` compares the winner with *every* competitor, including
its siblings (`riedel_wine` vs `ikea_wine`, or `cheers_loud` vs
`cheers_medium`). Ambiguous-but-real clinks abstain; with softmax the mass is
also split between siblings so each falls under its threshold.

Two-level decision:

```toml
[targets]
riedel_wine = { enabled = true, group = "glass", channel = 1, value = 10 }
ikea_wine   = { enabled = true, group = "glass", channel = 1, value = 20 }
[groups.glass]
threshold = 0.9
identity_margin = 0.0          # inside the group
identity_fallback = "best"     # best | group | abstain
fallback_channel = 1           # used by "group"
fallback_value = 255
```

1. **Detect** on the group score (softmax: sum of members; sigmoid: max):
   threshold, margin against the best *non-member* competitor (other groups,
   suppressors), negative veto.
2. **Identify** by argmax inside the group, with its own small margin; on
   failure follow `identity_fallback`.
3. Calibrate the FP budget per group; report identity confusion separately.
4. One decision implementation. The rule is currently re-implemented in
   `TriggerArbiter`, `metrics.runtime_decisions`/`runtime_pred_indices`,
   `operating_point.sweep`, `lit_module.fixed_threshold_trigger_counts` and
   `calibrate._count_fires`. Extract a vectorized `decide()` used by all,
   then add groups there once.
5. Optional model side: event head (BCE, event vs background) + identity head
   (CE over members, trained on positives only).

---

## 4. Still open from the review

| item | problem | fix |
|---|---|---|
| **A. FP calibration** | "venue" sweeps the *training* negatives; `WindowScorer` scores the first 0.4 s of each clip instead of the onset-aligned window; "library" includes positive recordings; suppressor wins counted as fires; grid stops at 0.95 and an unmet budget is saved silently | frame with `load_training_window`; held-out negatives + hardnegs (val side, test, or a `calibration` rule); count with `operating_point.sweep`; quantile grid to 0.999; flag unmet budget; report the Wilson upper bound |
| corpus duplicates | 232 filenames appear in several corpus folders; 104/232 sampled are byte-identical, incl. `-bar-hardnegs-19-PNY-299` vs `-cheers/-cheers-19-PNY-299` (same audio, conflicting labels) | content hash in `pretraining/_index.jsonl`; identical audio shares one split group; `sed check train` lists label conflicts |
| INT8 | `QuantizationPreset.PERFORMANCE` (symmetric activations) | `MIXED`; A/B against FP16 at the deployed operating point |
| BN recalibration | applied without checking it helps | score val before/after, keep the better |
| mixed sample rates | 32 kHz-sourced clips have an empty 16–20 kHz band in a 44.1 kHz model — a shortcut cue | warn at compose when native rate < 2·fmax; regenerate derived clips at the model rate |
| test discipline | cheers frozen test has 0 negatives; 1/1000 needs ≥ 3000 held-out negatives (rule of three) | frozen tests with negatives + hardnegs; group-bootstrap CIs on every reported rate |
| research | — | distil a strong audio foundation model (BEATs, EAT, ATST-Frame, PaSST) trained on the corpus into clink-cnn-v2/mn04; TTA over lead-in offsets {80, 120, 160} ms |

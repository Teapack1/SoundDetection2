# Training guide

Design choices for the two-stage workflow. The Train tab's Recommendations
panel (`sed.train.advice`) checks a configuration against them live.

## Stages

| | stage 1 — domain pretrain | stage 2 — venue fine-tune |
|---|---|---|
| question | glass clink or room? | which glass? |
| data | shared corpus, many sessions | a few hundred clips per vessel from one venue |
| init | random (or upstream) | from the stage-1 run |
| classes | coarse: `cheers`, other events, `hardnegs`, `_negative` | one class per vessel, `hardnegs`, `_negative` |
| frontend + normalization | chosen and fitted here | inherited unchanged |

Stage 2 inherits architecture, feature geometry and fitted normalization, so
those are stage-1 decisions. Map each vessel row to the parent `cheers` row
(`training.transfer_head_map`); cold rows at fine-tune learning rates collapse.

## Classes

- Targets fire, `hardnegs` (cutlery, metal, glass handling) is a suppressor,
  `_negative` is everything else. Split `_negative` into named negative-role
  buckets only when a bucket is large and worth tracking.
- Intensity is not a class: it depends on mic distance and gain. Keep it as
  metadata.

## Features

- 44.1/48 kHz, fmax ~20 kHz (vessel identity is in the upper partials),
  fmin 150–300 Hz, hop ~5 ms, window 0.4 s containing the decay.
- 128 mel bands detect a clink; 192–256 mel or linear bins are needed to tell
  vessels apart.
- Per-band z-score fitted on the training split (val excluded, seeded by
  `dataset.split_seed`), frozen into the bundle. Stage 2 checks fit, never
  refits.

## Architecture

Capacity is not the bottleneck; frontend resolution and the number of
independent recording sessions are. Candidates: `clink-cnn-v2` (242 k params,
built for 0.4 s impacts), `mn10`/`mn04` from scratch. ImageNet/AudioSet weights
did not help on this task.

## Schedule and regularization

| knob | stage 1 | stage 2 |
|---|---|---|
| depth | full | ~30 % of stages, never below two for sibling classes |
| lr | equal backbone/head, ~3e-4 | backbone ~5e-5, head ≤ 5× backbone |
| layer decay | 1.0 | end-to-end ratio (decay = ratio^(1/(stages−1))) |
| BatchNorm | trains; `bn_recalibrate` only with mixup, kept only if val selection does not drop | `freeze_batchnorm` on small data; `bn_recalibrate` is refused with frozen BN (it halved test AP on stored fine-tunes) |
| SpecAugment freq mask | < 10 % of rows | < 10 % of rows (the partial comb is the label) |
| mixup | 0.2–0.3 | off |
| pitch shift | ok | off or ≤ 0.3 semitone (shifts vessel identity) |
| class balance | `sqrt` / `balanced` sampler; losses unweighted | same |

## Objective

- `bce_logits` is the default. One-vs-rest BCE does push each sibling class
  down on the other siblings' clips; `cross_entropy` is fully supported and
  couples siblings through the softmax.
- `asymmetric_focal` is ASL: `focal_gamma_pos` (0), `focal_gamma_neg` (4) and
  `focal_clip` (0.05) act per target polarity.
- Mixup labels are presence labels (union of events; `_negative` only when
  nothing is present).

## Selection and validation

- Validation is split live per class by recording group, seeded by
  `dataset.split_seed`; seed replicates (`training.seed`) share it.
- Checkpoint selection and early stopping maximise `val/selection_score`
  (band-pAUC of macro recall vs false fires per 1000 non-target clips under the
  runtime decision). It needs negatives *and* hardnegs in val; without them it
  falls back to target AP and says so (`val/selection_score_fallback`).
- The ceiling on generalization is independent recording sessions per class.
  Overfitting within a few epochs means too few groups, not too few clips.

## Reading a bad run

| symptom | check |
|---|---|
| near-zero recall, more epochs do nothing | cold classifier rows (`transfer_head_map`) |
| detects clinks, cannot name the glass | fmax, band count, freq-mask width, pitch shift |
| barely better than parent | head lr ≫ backbone lr; depth too shallow |
| good val, poor deployed | thresholds uncalibrated; check `bn_recalibrated` in the manifest (before/after val score) |
| fires on cutlery | no suppressor class, or its role is not `suppressor` |
| everything shifted/flat | "Check fit" — venue outside the inherited scaling |

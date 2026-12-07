"""Lightning module wrapping the SED model and training logic."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from pathlib import Path

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import (
    MulticlassAveragePrecision,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
    MultilabelAveragePrecision,
    MultilabelF1Score,
    MultilabelPrecision,
    MultilabelRecall,
)

from sed.audio.features import (
    feature_band_count,
    feature_channels,
    feature_frame_count_for_cfg,
)
from sed.config import Config
from sed.train.backbones import apply_train_depth, describe_train_depth
from sed.train.fine_tuning import resolve_fine_tune_plan
from sed.train.model import AsymmetricLoss, SedModel
from sed.train.objective import (
    BCE_LOSSES,
    is_single_label_loss,
    logits_to_probabilities,
    objective_name,
    targets_to_indices,
)


log = logging.getLogger(__name__)


# Checkpoint selection and early stopping both maximise VAL_SELECTION_KEY: the
# band-pAUC of the runtime-gated macro-recall vs false-fires-per-1000 curve
# (see sed.train.operating_point.selection_score). It rewards detecting and
# naming every firing class while penalising fires on negatives and suppressor
# near-misses, without committing to one threshold — thresholds are calibrated
# after training. The fixed-threshold numbers below are logged as diagnostics.
VAL_SELECTION_KEY = "val/selection_score"
VAL_SELECTION_FALLBACK_KEY = "val/selection_score_fallback"
FIXED_SELECTION_THRESHOLD = 0.90
VAL_FIXED_RECALL_KEY = "val/recall_macro_targets_at_0_9"
VAL_FIXED_FP_KEY = "val/positive_triggers_per_1000_negatives_at_0_9"
VAL_FIXED_NEGATIVE_COUNT_KEY = "val/negative_clip_count"
VAL_FIXED_NEGATIVE_TRIGGER_COUNT_KEY = (
    "val/positive_trigger_count_on_negatives_at_0_9"
)


def fixed_threshold_trigger_counts(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    *,
    negative_indices: Sequence[int] = (),
    threshold: float = FIXED_SELECTION_THRESHOLD,
    negative_max: float = 0.5,
    margin_to_second_best: float = 0.0,
    firing_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return sufficient statistics for fixed-threshold trigger selection.

    This replays the single-window runtime decision contract: the strongest
    non-negative class is considered, then the negative veto, class margin, and
    shared confidence threshold can abstain.  ``firing_mask`` (per class) marks
    which of those may actually fire — a suppressor class competes for the
    window but blocks the trigger when it wins, matching
    ``sed.runtime.smooth.TriggerArbiter``.  The returned tuple is
    ``(target_tp, target_support, negative_triggers, negative_clips)``.  Keeping
    counts instead of averaging batches makes the epoch metric independent of
    batch size and straightforward to reduce across distributed workers.
    """
    if probabilities.ndim != 2:
        raise ValueError(
            "fixed-threshold validation expects probabilities shaped (batch, classes)"
        )
    num_classes = int(probabilities.shape[1])
    if targets.ndim == 1:
        target_bin = F.one_hot(targets.long(), num_classes=num_classes).bool()
    elif targets.ndim == 2 and targets.shape == probabilities.shape:
        target_bin = targets >= 0.5
    else:
        raise ValueError(
            "fixed-threshold validation targets must be class indices or match probabilities"
        )

    negative_index_set = set(negative_indices)
    positive_indices = [
        idx for idx in range(num_classes)
        if idx not in negative_index_set
    ]
    target_tp = torch.zeros(num_classes, dtype=torch.long, device=probabilities.device)
    target_support = target_bin.sum(dim=0, dtype=torch.long)
    zero = torch.zeros((), dtype=torch.long, device=probabilities.device)
    if not positive_indices or probabilities.shape[0] == 0:
        return target_tp, target_support, zero, zero

    positive_index = torch.tensor(
        positive_indices, dtype=torch.long, device=probabilities.device
    )
    positive_probabilities = probabilities.index_select(1, positive_index)
    winner_column = positive_probabilities.argmax(dim=1)
    row_index = torch.arange(probabilities.shape[0], device=probabilities.device)
    winner_index = positive_index[winner_column]
    winner_score = positive_probabilities[row_index, winner_column]
    triggered = winner_score >= float(threshold)

    if negative_indices:
        neg_index_tensor = torch.tensor(
            list(negative_indices), dtype=torch.long, device=probabilities.device
        )
        triggered &= (
            probabilities.index_select(1, neg_index_tensor) <= float(negative_max)
        ).all(dim=1)
    if len(positive_indices) > 1 and margin_to_second_best > 0:
        runner_up = positive_probabilities.topk(k=2, dim=1).values[:, 1]
        triggered &= (winner_score - runner_up) >= float(margin_to_second_best)
    if firing_mask is not None:
        # A suppressor won: nothing fires. It still won the argmax above, so a
        # clip the model assigns to cutlery cannot be scored as a glass hit.
        triggered &= firing_mask.to(probabilities.device)[winner_index]

    predicted = F.one_hot(winner_index, num_classes=num_classes).bool()
    target_tp = (predicted & target_bin & triggered.unsqueeze(1)).sum(
        dim=0, dtype=torch.long
    )

    # A false-trigger opportunity is any clip whose true label cannot fire:
    # negative-role clips AND suppressor-labelled near-misses (cutlery firing a
    # glass class is the false alarm that matters most in a venue).
    firing_index = positive_index
    if firing_mask is not None:
        firing_cols = [
            idx for idx in positive_indices
            if bool(firing_mask[idx])
        ]
        firing_index = torch.tensor(firing_cols, dtype=torch.long, device=probabilities.device)
    any_true_firing = (
        target_bin.index_select(1, firing_index).any(dim=1)
        if firing_index.numel() else torch.zeros_like(triggered)
    )
    truly_negative = target_bin.any(dim=1) & ~any_true_firing
    negative_clips = truly_negative.sum(dtype=torch.long)
    negative_triggers = (triggered & truly_negative).sum(dtype=torch.long)
    return target_tp, target_support, negative_triggers, negative_clips


def summarize_fixed_threshold_counts(
    target_tp: torch.Tensor,
    target_support: torch.Tensor,
    negative_triggers: torch.Tensor,
    negative_clips: torch.Tensor,
    *,
    negative_indices: Sequence[int] = (),
    firing_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute target macro recall and negative triggers/1000 from counts.

    Unsupported target classes contribute zero recall, matching the existing
    explicit-class torchmetrics behavior.  A validation split with no truly
    negative clips reports a finite 0.0 rate; the separately logged negative
    count makes that absence explicit in reports instead of leaking a NaN into
    checkpoint selection.

    ``firing_mask`` excludes suppressor classes from the recall average: they
    are outputs the system deliberately never fires, so counting their
    (necessarily zero) recall would penalize every checkpoint equally and
    compress the metric that ranks them.
    """
    negative_index_set = set(negative_indices)
    target_indices = [
        idx for idx in range(int(target_support.numel()))
        if idx not in negative_index_set
        and (firing_mask is None or bool(firing_mask[idx]))
    ]
    # Float64 keeps exact count ratios such as 19/20 aligned with the persisted
    # 0.95 eligibility gate instead of rounding just below it in float32.
    dtype = torch.float64
    if target_indices:
        index = torch.tensor(target_indices, dtype=torch.long, device=target_support.device)
        support = target_support.index_select(0, index).to(dtype)
        true_positives = target_tp.index_select(0, index).to(dtype)
        recall_by_class = torch.where(
            support > 0,
            true_positives / support.clamp_min(1.0),
            torch.zeros_like(support),
        )
        macro_recall = recall_by_class.mean()
    else:
        macro_recall = torch.zeros((), dtype=dtype, device=target_support.device)

    negative_total = negative_clips.to(dtype)
    fp_per_1000 = torch.where(
        negative_total > 0,
        1000.0 * negative_triggers.to(dtype) / negative_total.clamp_min(1.0),
        torch.zeros_like(negative_total),
    )
    return macro_recall, fp_per_1000


def _fmt_param_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


# A mixed-in component weighted below this is effectively absent from a
# log-domain blend, so it contributes no labels (the dominant one always does).
MIXUP_LABEL_FLOOR = 0.2


def mixup_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float,
    *,
    negative_indices: Sequence[int] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch mixup with presence (union) labels.

    The labels say what is *in* the mix, not how much of it: a clink blended
    with background is still a clink, so it is labelled a clink at full
    strength — never a 60 % clink and 40 % ``_negative``. Each component whose
    weight reaches ``MIXUP_LABEL_FLOOR`` (and always the dominant one)
    contributes its labels; event columns (targets and suppressors) take the
    union. Negative-role columns describe the *absence* of events, so they stay
    1 only when no contributing component carries an event.

    Labels stay hard 0/1, so this composes with BCE and the asymmetric loss.
    Single-label CE cannot express two present classes and is not mixed.
    """
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    perm = torch.randperm(x.shape[0], device=x.device)
    x_mix = lam * x + (1.0 - lam) * x[perm]

    use_a = lam >= MIXUP_LABEL_FLOOR or lam >= 1.0 - lam
    use_b = (1.0 - lam) >= MIXUP_LABEL_FLOOR or (1.0 - lam) > lam
    zeros = torch.zeros_like(y)
    y_mix = torch.maximum(y if use_a else zeros, y[perm] if use_b else zeros)
    negative = [int(i) for i in negative_indices]
    if negative:
        events = [i for i in range(y.shape[1]) if i not in set(negative)]
        if events:
            has_event = y_mix[:, events].amax(dim=1, keepdim=True) >= 0.5
            y_mix[:, negative] = torch.where(
                has_event, torch.zeros_like(y_mix[:, negative]), y_mix[:, negative],
            )
    return x_mix, y_mix


def split_decay_param_groups(params: list, lr: float, weight_decay: float) -> list[dict]:
    """AdamW hygiene: biases and norm-affine (1-D) parameters skip weight decay."""
    decayed = [p for p in params if p.ndim > 1]
    undecayed = [p for p in params if p.ndim <= 1]
    groups: list[dict] = []
    if decayed:
        groups.append({"params": decayed, "lr": lr, "weight_decay": weight_decay})
    if undecayed:
        groups.append({"params": undecayed, "lr": lr, "weight_decay": 0.0})
    return groups


class SedLitModule(L.LightningModule):
    def __init__(self, cfg: Config, classes: list[str]):
        super().__init__()
        self.cfg = cfg
        self.classes = classes
        self.num_classes = len(classes)
        # Which outputs may fire, so checkpoint selection scores the decision
        # layer that will actually be deployed. None (every non-negative class
        # fires) leaves the metric bit-identical to before.
        roles = cfg.class_roles(list(classes))
        self._roles = dict(roles)
        self._val_probs: list[torch.Tensor] = []
        self._val_targets: list[torch.Tensor] = []
        self.negative_indices: list[int] = [
            i for i, name in enumerate(classes) if roles.get(name) == "negative"
        ]
        self._firing_mask: torch.Tensor | None = (
            None
            if all(role != "suppressor" for role in roles.values())
            else torch.tensor(
                [roles.get(name) == "target" for name in classes], dtype=torch.bool,
            )
        )
        self.single_label = is_single_label_loss(cfg)
        self.frame_task = cfg.model.task == "frame"
        self.mixup_alpha = float(getattr(cfg.training, "mixup_alpha", 0.0) or 0.0)
        if self.frame_task:
            # Frame targets may overlap, so even projects that normally use
            # single-label clip classification train frame SED with BCE.
            self.single_label = False
        self.loss_name = objective_name(cfg)
        self._mixup_active = (
            self.mixup_alpha > 0
            and not self.frame_task
            and (self.loss_name in BCE_LOSSES or self.loss_name == "asymmetric_focal")
        )
        if self.mixup_alpha > 0 and not self._mixup_active:
            log.warning(
                "training.mixup_alpha=%s is ignored for loss %r — mixup labels "
                "mark every class present in the mix, which a single-label "
                "objective cannot express",
                self.mixup_alpha,
                self.loss_name,
            )

        self.model = SedModel(
            backbone_name=cfg.model.backbone,
            num_classes=self.num_classes,
            pretrained=cfg.model.pretrained,
            n_bands=feature_band_count(cfg.features, cfg.model.sample_rate),
            n_frames=feature_frame_count_for_cfg(cfg),
            params=dict(cfg.model.params),
            task=cfg.model.task,
            input_channels=feature_channels(cfg.features),
            head_dropout=cfg.training.head_dropout,
        )

        # Block-level freezing ("train depth"): freeze a leading prefix of the
        # backbone and (optionally) hold frozen-stage BatchNorm in eval so its
        # running stats don't drift. The head is always trainable.
        self.fine_tune_plan = resolve_fine_tune_plan(cfg)
        self._fine_tune_unfrozen = self.fine_tune_plan.warmup_epochs == 0
        self.freeze_info, self._frozen_modules = self._apply_train_depth(
            self.fine_tune_plan.initial_depth,
        )
        self.target_freeze_info = describe_train_depth(
            self.model,
            self.fine_tune_plan.target_depth,
            freeze_batchnorm=cfg.training.freeze_batchnorm,
        )
        self.target_freeze_info["fine_tune_plan"] = self.fine_tune_plan.to_payload()

        if self.frame_task:
            self.loss_fn = nn.BCEWithLogitsLoss()
        elif self.single_label:
            # Class frequency is corrected once, in the model-agnostic
            # dataloader sampler. Keep an explicit all-one buffer so historical
            # checkpoints that stored loss weights remain load-compatible.
            self.loss_fn = nn.CrossEntropyLoss(weight=torch.ones(self.num_classes))
        elif self.loss_name == "asymmetric_focal":
            self.loss_fn = AsymmetricLoss(
                gamma_pos=cfg.training.focal_gamma_pos,
                gamma_neg=cfg.training.focal_gamma_neg,
                clip=cfg.training.focal_clip,
            )
        elif self.loss_name in BCE_LOSSES:
            self.loss_fn = nn.BCEWithLogitsLoss(
                pos_weight=torch.ones(self.num_classes)
            )
        else:
            raise ValueError(
                "Unsupported training.loss. Use cross_entropy/categorical_crossentropy, "
                "asymmetric_focal, or bce_logits."
            )

        if self.single_label:
            self.val_ap = MulticlassAveragePrecision(num_classes=self.num_classes, average=None)
            self.val_f1 = MulticlassF1Score(num_classes=self.num_classes, average=None)
            self.val_precision = MulticlassPrecision(num_classes=self.num_classes, average=None)
            self.val_recall = MulticlassRecall(num_classes=self.num_classes, average=None)
        else:
            self.val_ap = MultilabelAveragePrecision(num_labels=self.num_classes, average=None)
            self.val_f1 = MultilabelF1Score(num_labels=self.num_classes, average=None,
                                            threshold=0.5)
            self.val_precision = MultilabelPrecision(
                num_labels=self.num_classes, average=None, threshold=0.5
            )
            self.val_recall = MultilabelRecall(
                num_labels=self.num_classes, average=None, threshold=0.5
            )

        # Fixed-threshold selection is count-based rather than a torchmetrics
        # average so it exactly represents all validation clips.  Non-persistent
        # buffers follow the module's device but do not alter checkpoint format.
        self.register_buffer(
            "_val_fixed_target_tp", torch.zeros(self.num_classes, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_val_fixed_target_support", torch.zeros(self.num_classes, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_val_fixed_negative_triggers", torch.zeros((), dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_val_fixed_negative_clips", torch.zeros((), dtype=torch.long),
            persistent=False,
        )

    # ---- forward / steps -------------------------------------------------

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        _ = batch_idx
        x, y = batch
        if self.frame_task:
            logits = self.model.forward_frames(x)
            targets = F.adaptive_max_pool1d(y, logits.shape[1]).transpose(1, 2)
            loss = self.loss_fn(logits, targets)
            self.log("train/loss", loss, on_epoch=True, prog_bar=True)
            return loss
        if self._mixup_active and x.shape[0] > 1:
            x, y = mixup_batch(
                x, y, self.mixup_alpha, negative_indices=self.negative_indices,
            )
        logits = self(x)
        loss = self.loss_fn(logits, targets_to_indices(y)) if self.single_label else self.loss_fn(logits, y)
        self.log("train/loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        _ = batch_idx
        x, y = batch
        if self.frame_task:
            frame_logits = self.model.forward_frames(x)
            frame_targets = F.adaptive_max_pool1d(y, frame_logits.shape[1]).transpose(1, 2)
            loss = self.loss_fn(frame_logits, frame_targets)
            logits = frame_logits.amax(dim=1)
            y = frame_targets.amax(dim=1)
        else:
            logits = self(x)
            loss = None
        y_idx = targets_to_indices(y)
        if loss is None:
            loss = self.loss_fn(logits, y_idx) if self.single_label else self.loss_fn(logits, y)
        prob = logits_to_probabilities(logits, self.cfg)
        if self.single_label:
            self.val_ap.update(prob, y_idx)
            self.val_f1.update(prob, y_idx)
            self.val_precision.update(prob, y_idx)
            self.val_recall.update(prob, y_idx)
        else:
            y_int = (y >= 0.5).int()
            self.val_ap.update(prob, y_int)
            self.val_f1.update(prob, y_int)
            self.val_precision.update(prob, y_int)
            self.val_recall.update(prob, y_int)
        fixed_counts = fixed_threshold_trigger_counts(
            prob.detach(),
            y_idx if self.single_label else y,
            negative_indices=self.negative_indices,
            threshold=FIXED_SELECTION_THRESHOLD,
            negative_max=float(self.cfg.inference.negative_max),
            margin_to_second_best=float(self.cfg.inference.margin_to_second_best),
            firing_mask=self._firing_mask,
        )
        self._val_fixed_target_tp.add_(fixed_counts[0])
        self._val_fixed_target_support.add_(fixed_counts[1])
        self._val_fixed_negative_triggers.add_(fixed_counts[2])
        self._val_fixed_negative_clips.add_(fixed_counts[3])
        self._val_probs.append(prob.detach().float().cpu())
        self._val_targets.append(
            F.one_hot(y_idx, self.num_classes).float().cpu()
            if self.single_label else (y >= 0.5).float().cpu()
        )
        if self.single_label:
            acc = (torch.argmax(prob, dim=1) == y_idx).float().mean()
        else:
            # Multi-label: argmax accuracy is ill-defined; use per-label
            # correctness at 0.5 so the tie-break metric stays meaningful.
            acc = ((prob >= 0.5).int() == (y >= 0.5).int()).float().mean()
        self.log("val/loss", loss, prog_bar=True, on_epoch=True)
        self.log("val/accuracy", acc, prog_bar=True, on_epoch=True, batch_size=x.shape[0])
        return loss

    def on_validation_epoch_end(self):
        ap = self.val_ap.compute()
        f1 = self.val_f1.compute()
        precision = self.val_precision.compute()
        recall = self.val_recall.compute()
        for i, name in enumerate(self.classes):
            self.log(f"val/ap/{name}", ap[i])
            self.log(f"val/f1/{name}", f1[i])
            self.log(f"val/p/{name}", precision[i])
            self.log(f"val/r/{name}", recall[i])
        # Macro mean across the classes the system actually fires on — not
        # `_negative`, and not suppressor outputs, whose job is to win windows
        # rather than to trigger.
        negative_index_set = set(self.negative_indices)
        target_mask = torch.tensor(
            [
                i not in negative_index_set
                and (self._firing_mask is None or bool(self._firing_mask[i]))
                for i in range(self.num_classes)
            ],
            device=ap.device,
        )
        self.log("val/ap_macro_targets", ap[target_mask].mean() if target_mask.any() else ap.mean(), prog_bar=True)
        self.log("val/f1_macro_targets", f1[target_mask].mean() if target_mask.any() else f1.mean(), prog_bar=True)
        fixed_target_tp = self._distributed_sum(self._val_fixed_target_tp)
        fixed_target_support = self._distributed_sum(self._val_fixed_target_support)
        fixed_negative_triggers = self._distributed_sum(self._val_fixed_negative_triggers)
        fixed_negative_clips = self._distributed_sum(self._val_fixed_negative_clips)
        fixed_recall, fixed_fp_per_1000 = summarize_fixed_threshold_counts(
            fixed_target_tp,
            fixed_target_support,
            fixed_negative_triggers,
            fixed_negative_clips,
            negative_indices=self.negative_indices,
            firing_mask=self._firing_mask,
        )
        self.log(VAL_FIXED_RECALL_KEY, fixed_recall, prog_bar=True)
        self.log(VAL_FIXED_FP_KEY, fixed_fp_per_1000, prog_bar=True)
        self.log(VAL_FIXED_NEGATIVE_COUNT_KEY, fixed_negative_clips.float())
        self.log(
            VAL_FIXED_NEGATIVE_TRIGGER_COUNT_KEY,
            fixed_negative_triggers.float(),
        )
        target_ap = ap[target_mask].mean() if target_mask.any() else ap.mean()
        score, fallback = self._selection_score(float(target_ap))
        self.log(VAL_SELECTION_KEY, score, prog_bar=True)
        self.log(VAL_SELECTION_FALLBACK_KEY, float(fallback))
        self._val_probs.clear()
        self._val_targets.clear()
        self.val_ap.reset()
        self.val_f1.reset()
        self.val_precision.reset()
        self.val_recall.reset()
        self._val_fixed_target_tp.zero_()
        self._val_fixed_target_support.zero_()
        self._val_fixed_negative_triggers.zero_()
        self._val_fixed_negative_clips.zero_()

    def _selection_score(self, target_ap: float) -> tuple[float, bool]:
        """(score, fell_back) for checkpoint selection and early stopping.

        The operating-curve band-pAUC when validation has both target and
        non-target clips; otherwise target AP (still threshold-free), and 0.0
        as the last resort so the monitored value is always finite.
        """
        from sed.train.operating_point import selection_score, sweep

        score = None
        if self._val_probs:
            curve = sweep(
                torch.cat(self._val_probs).numpy(),
                torch.cat(self._val_targets).numpy(),
                list(self.classes),
                negative_max=float(self.cfg.inference.negative_max),
                margin=float(self.cfg.inference.margin_to_second_best),
                roles=self._roles,
            )
            score = selection_score(curve)
        if score is not None and math.isfinite(score):
            return float(score), False
        if math.isfinite(target_ap):
            return float(target_ap), True
        return 0.0, True

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Loss-function buffers are not part of the model: drop any the
        current objective does not define, so a checkpoint loads regardless of
        which loss implementation wrote it."""
        state = checkpoint.get("state_dict") or {}
        current = set(self.state_dict())
        for key in [k for k in state if k.startswith("loss_fn.") and k not in current]:
            del state[key]

    def on_validation_epoch_start(self):
        self._val_probs.clear()
        self._val_targets.clear()

    @staticmethod
    def _distributed_sum(value: torch.Tensor) -> torch.Tensor:
        """Return a detached all-rank sum without changing the local buffer."""
        result = value.detach().clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(result, op=torch.distributed.ReduceOp.SUM)
        return result

    # ---- optimiser -------------------------------------------------------

    def on_train_epoch_start(self):
        # The optimiser is deliberately created with all backbone parameters;
        # only ``requires_grad`` changes here. This makes scheduled unfreezing
        # deterministic and avoids rebuilding optimiser state mid-run.
        self._maybe_unfreeze_for_fine_tune(int(self.current_epoch))
        # Keep frozen stages, plus every encoder BatchNorm requested by
        # freeze_batchnorm, in eval mode. Lightning resets the whole module to
        # train() at each epoch, so this must be re-applied every time.
        for module in self._frozen_modules:
            module.eval()

    def _apply_train_depth(self, depth: str) -> tuple[dict, list[nn.Module]]:
        info, frozen_modules = apply_train_depth(
            self.model,
            depth,
            freeze_batchnorm=self.cfg.training.freeze_batchnorm,
        )
        info["fine_tune_plan"] = self.fine_tune_plan.to_payload()
        return info, frozen_modules

    def _maybe_unfreeze_for_fine_tune(self, epoch: int) -> bool:
        if self._fine_tune_unfrozen or epoch < self.fine_tune_plan.warmup_epochs:
            return False
        self.freeze_info, self._frozen_modules = self._apply_train_depth(
            self.fine_tune_plan.target_depth,
        )
        self._fine_tune_unfrozen = True
        log.info(
            "fine-tune unfreeze at epoch %d: train depth=%s, "
            "trainable=%s/%s params, %d/%d stages%s",
            epoch + 1,
            self.freeze_info.get("train_depth"),
            _fmt_param_count(int(self.freeze_info.get("trainable_params") or 0)),
            _fmt_param_count(int(self.freeze_info.get("total_params") or 0)),
            len(self.freeze_info.get("trainable_stages") or []),
            int(self.freeze_info.get("n_stages") or 0),
            " · BN frozen" if self.freeze_info.get("freeze_batchnorm") else "",
        )
        if getattr(self, "_trainer", None) is not None:
            self.log("train/unfreeze_epoch", float(epoch), prog_bar=False)
        return True

    def configure_optimizers(self):
        head_params = list(self.model.head.parameters())
        head_ids = {id(p) for p in head_params}
        lr_backbone = self.cfg.training.lr_backbone
        decay = self.cfg.training.lr_layer_decay

        # Per-stage LR groups: deeper (later) stages get the full lr_backbone;
        # earlier stages are scaled down by lr_layer_decay**depth_from_top. With
        # decay == 1.0 this reproduces the original single backbone group.
        weight_decay = self.cfg.training.weight_decay
        param_groups: list[dict] = []
        assigned: set[int] = set(head_ids)
        stages = self.model.backbone_stages()
        for depth_from_top, (name, params) in enumerate(reversed(stages)):
            # Include frozen-but-scheduled parameters now. They have no grads
            # until the policy opens them, then retain normal AdamW state.
            trainable = [p for p in params if id(p) not in assigned]
            for p in trainable:
                assigned.add(id(p))
            if trainable:
                lr = lr_backbone * (decay ** depth_from_top) if decay < 1.0 else lr_backbone
                param_groups.extend(split_decay_param_groups(trainable, lr, weight_decay))
        # Any remaining trainable backbone params (not under a stage) at lr_backbone.
        leftover = [p for p in self.model.parameters() if id(p) not in assigned]
        for p in leftover:
            assigned.add(id(p))
        if leftover:
            param_groups.extend(split_decay_param_groups(leftover, lr_backbone, weight_decay))
        param_groups.extend(
            split_decay_param_groups(head_params, self.cfg.training.lr_head, weight_decay)
        )
        optim = torch.optim.AdamW(param_groups)

        # Linear warmup + cosine
        from torch.optim.lr_scheduler import LambdaLR
        warmup_epochs = self.cfg.training.warmup_epochs
        total_epochs = self.cfg.training.epochs

        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / max(1, warmup_epochs)
            progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
            return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.141592653589793)).item())

        sched = LambdaLR(optim, lr_lambda)
        return {"optimizer": optim, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}


def load_classes(dataset_dir: Path) -> list[str]:
    with open(dataset_dir / "classes.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [str(c) for c in data]
    return data["classes"]

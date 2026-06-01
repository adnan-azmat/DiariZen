import numpy as np
import torch
import torch.nn as nn

from accelerate.logging import get_logger

from diarizen.stno_utils import summarize_stno_metrics
from diarizen.trainer_dual_opt import Trainer as BaseTrainer


logger = get_logger(__name__)


class Trainer(BaseTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.accelerator.print(self.model)
        self.grad_history = []

        trainer_args = self.config["trainer"]["args"]
        target_pos_weight = trainer_args.get("target_pos_weight")
        other_pos_weight = trainer_args.get("other_pos_weight")

        self.target_loss = nn.BCEWithLogitsLoss(
            pos_weight=None if target_pos_weight is None else torch.tensor([target_pos_weight], device=self.device)
        )
        self.other_loss = nn.BCEWithLogitsLoss(
            pos_weight=None if other_pos_weight is None else torch.tensor([other_pos_weight], device=self.device)
        )
        self.metric_threshold = trainer_args.get("metric_threshold", 0.5)

    def compute_grad_norm(self, model):
        total_norm = 0.0
        for parameter in model.parameters():
            if parameter.grad is not None:
                param_norm = parameter.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        return total_norm ** 0.5

    def auto_clip_grad_norm_(self, model):
        grad_norm = self.compute_grad_norm(model)
        self.grad_history.append(grad_norm)
        if len(self.grad_history) > self.gradient_history_size:
            self.grad_history.pop(0)
        clip_value = np.percentile(self.grad_history, self.gradient_percentile)
        self.accelerator.clip_grad_norm_(model.parameters(), clip_value)

    def compute_losses(self, logits, target):
        target_loss = self.target_loss(logits[..., 0], target[..., 0])
        other_loss = self.other_loss(logits[..., 1], target[..., 1])
        total = target_loss + other_loss
        return total, target_loss, other_loss

    def training_step(self, batch, batch_idx):
        self.optimizer_small.zero_grad()
        self.optimizer_big.zero_grad()

        logits = self.model(batch["xs"], batch["enroll"])
        loss, target_loss, other_loss = self.compute_losses(logits, batch["target"])
        if torch.isnan(loss):
            return None

        self.accelerator.backward(loss)
        if self.accelerator.sync_gradients:
            self.auto_clip_grad_norm_(self.model)
        self.optimizer_small.step()
        self.optimizer_big.step()
        return {
            "Loss": loss.detach().float(),
            "LossTarget": target_loss.detach().float(),
            "LossOther": other_loss.detach().float(),
        }

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        logits = self.model(batch["xs"], batch["enroll"])
        loss, target_loss, other_loss = self.compute_losses(logits, batch["target"])
        metrics = summarize_stno_metrics(logits, batch["target"], threshold=self.metric_threshold)
        return {
            "Loss": loss.detach().float(),
            "LossTarget": target_loss.detach().float(),
            "LossOther": other_loss.detach().float(),
            **{key: value.detach().float() for key, value in metrics.items()},
        }

    def validation_epoch_end(self, validation_epoch_output):
        metric_keys = validation_epoch_output[0].keys()
        metric_means = {}
        for key in metric_keys:
            metric_items = [step_out[key] for step_out in validation_epoch_output]
            metric_mean = sum(metric_items) / len(metric_items)
            metric_means[key] = metric_mean
            self.writer.add_scalar(f"Validation_Epoch/{key}", metric_mean, self.state.epochs_trained)

        logger.info(
            "Validation epoch %s: loss=%.4f stno_macro_f1_tno=%.4f target_f1=%.4f other_f1=%.4f",
            self.state.epochs_trained,
            metric_means["Loss"],
            metric_means["stno_macro_f1_tno"],
            metric_means["target_f1"],
            metric_means["other_f1"],
        )
        return metric_means["stno_macro_f1_tno"]


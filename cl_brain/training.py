from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Tuple


import random

import torch
from torch import nn
import torch.nn.functional as F

from .data_utils import TaskBuffer
from .models.snn import SNNClassifier
from .utils import GateHyperParams, apply_gradient_gates


@dataclass
class TaskConfig:
    epochs: int = 5
    noise_std: float = 0.1
    log_interval: int = 100
    lambda_ctx: float = 0.1
    lambda_z: float = 0.1
    teacher_forcing_start: float = 1.0
    teacher_forcing_end: float = 0.0
    use_teacher_prompts_only: bool = False


@dataclass
class StabilityConfig:
    lambda_distill: float = 1.0
    buffer_batch_size: int = 128
    gate_hparams: GateHyperParams = GateHyperParams()


@dataclass
class ContextPretrainConfig:
    epochs: int = 5
    noise_std: float = 0.0
    lambda_ctx: float = 0.5
    lambda_z: float = 1.0
    lr: float = 1e-3
    log_interval: int = 100


def accuracy_from_logits(logits, targets):
    preds = logits.argmax(dim=-1)
    return (preds == targets).float().mean().item()


def train_task(
    model: SNNClassifier,
    data_loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    config: TaskConfig,
    task_id: int,
) -> List[Dict[str, float]]:
    criterion = nn.CrossEntropyLoss()
    context_criterion = nn.CrossEntropyLoss()
    stats = []
    for epoch in range(config.epochs):
        model.train()
        model.reset_context_state()
        tf_prob = _teacher_forcing_prob(config, epoch, config.epochs)
        for batch_idx, (batch_x, batch_y) in enumerate(data_loader):
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            model.reset_fast_weights(task_id)
            teacher_prompt = model.get_prompt(
                task_id=task_id, batch_size=batch_x.size(0), device=device
            )
            inferred_prompt, _ = model.infer_prompt(batch_x, update_state=True)
            used_teacher_prompt = True
            if config.use_teacher_prompts_only:
                prompt = teacher_prompt
            else:
                use_teacher_prompt = random.random() < tf_prob
                prompt = teacher_prompt if use_teacher_prompt else inferred_prompt
                used_teacher_prompt = use_teacher_prompt

            logits, task_logits, _ = model(
                batch_x, prompt, task_id=task_id, noise_std=config.noise_std
            )
            readout_rep = model.get_readout_representation()
            loss_class = criterion(logits, batch_y)
            ctx_targets = torch.full((batch_x.size(0),), task_id, dtype=torch.long, device=device)
            loss_context = context_criterion(task_logits, ctx_targets)
            z_match = F.mse_loss(inferred_prompt, teacher_prompt)
            loss = loss_class + config.lambda_ctx * loss_context + config.lambda_z * z_match
            loss.backward()
            optimizer.step()

            if (batch_idx + 1) % config.log_interval == 0:
                acc = accuracy_from_logits(logits.detach(), batch_y)
                ctx_acc = accuracy_from_logits(task_logits.detach(), ctx_targets)
                stats.append(
                    {
                        "epoch": epoch + 1,
                        "step": batch_idx + 1,
                        "loss": loss.item(),
                        "cls_loss": loss_class.item(),
                        "ctx_loss": loss_context.item(),
                        "z_match": z_match.item(),
                        "acc": acc,
                        "ctx_acc": ctx_acc,
                        "teacher_prompt_prob": tf_prob,
                        "used_teacher_prompt": used_teacher_prompt,
                    }
                )
            model.fast_hebbian_update(batch_y, task_id=task_id, representation=readout_rep)
    return stats


def evaluate(
    model: SNNClassifier,
    data_loader,
    device: torch.device,
    task_id: int,
    use_self_prompt: bool = False,
    use_fast_weights: bool = True,
) -> Tuple[float, float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    context_criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_ctx_loss = 0.0
    total_correct = 0
    total_ctx_correct = 0
    total_samples = 0
    model.reset_context_state()
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)
            model.reset_fast_weights(task_id)
            if use_self_prompt:
                prompt, _ = model.infer_prompt(x, update_state=True)
            else:
                prompt = model.get_prompt(task_id=task_id, batch_size=x.size(0), device=device)
            logits, task_logits, _ = model(
                x,
                prompt,
                task_id=task_id,
                noise_std=0.0,
                use_fast_weights=use_fast_weights,
            )
            loss = criterion(logits, y)
            ctx_targets = torch.full((x.size(0),), task_id, dtype=torch.long, device=device)
            ctx_loss = context_criterion(task_logits, ctx_targets)
            total_loss += loss.item() * x.size(0)
            total_ctx_loss += ctx_loss.item() * x.size(0)
            total_correct += (logits.argmax(dim=-1) == y).sum().item()
            total_ctx_correct += (task_logits.argmax(dim=-1) == ctx_targets).sum().item()
            total_samples += x.size(0)
            model.fast_hebbian_update(y, task_id=task_id)
    avg_loss = total_loss / max(1, total_samples)
    avg_ctx_loss = total_ctx_loss / max(1, total_samples)
    acc = total_correct / max(1, total_samples)
    ctx_acc = total_ctx_correct / max(1, total_samples)
    return avg_loss, acc, ctx_acc


def snapshot_teacher(model: SNNClassifier) -> SNNClassifier:
    teacher = deepcopy(model)
    for param in teacher.parameters():
        param.requires_grad_(False)
    teacher.reset_context_state()
    teacher.eval()
    return teacher


def distillation_loss(student_logits, teacher_logits):
    student_prob = torch.softmax(student_logits, dim=-1)
    teacher_prob = torch.softmax(teacher_logits, dim=-1)
    return nn.MSELoss()(student_prob, teacher_prob)


def train_task2_with_stability(
    model: SNNClassifier,
    teacher: SNNClassifier,
    task_loader,
    task_buffer: TaskBuffer,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    config: TaskConfig,
    stability: StabilityConfig,
    neuron_gates,
    task2_id: int,
    buffer_task_id: int,
) -> List[Dict[str, float]]:
    criterion = nn.CrossEntropyLoss()
    context_criterion = nn.CrossEntropyLoss()
    stats = []
    for epoch in range(config.epochs):
        model.train()
        model.reset_context_state()
        teacher.reset_context_state()
        tf_prob = _teacher_forcing_prob(config, epoch, config.epochs)
        for batch_idx, (x2, y2) in enumerate(task_loader):
            x2 = x2.to(device)
            y2 = y2.to(device)
            optimizer.zero_grad()
            model.reset_fast_weights(task2_id)
            teacher_prompt = model.get_prompt(
                task_id=task2_id, batch_size=x2.size(0), device=device
            )
            inferred_prompt, _ = model.infer_prompt(x2, update_state=True)
            logits2, task_logits2, _ = model(
                x2, teacher_prompt, task_id=task2_id, noise_std=config.noise_std
            )
            rep_task2 = model.get_readout_representation()
            task_loss = criterion(logits2, y2)
            ctx_targets = torch.full((x2.size(0),), task2_id, dtype=torch.long, device=device)
            ctx_loss = context_criterion(task_logits2, ctx_targets)
            z_match = F.mse_loss(inferred_prompt, teacher_prompt)

            buf_x, buf_y = task_buffer.sample(stability.buffer_batch_size)
            buf_x = buf_x.to(device)
            buf_y = buf_y.to(device)
            with torch.no_grad():
                teacher.reset_context_state()
                teacher_prompt = teacher.get_prompt(
                    task_id=buffer_task_id, batch_size=buf_x.size(0), device=device
                )
                teacher_logits, _, _ = teacher(
                    buf_x, teacher_prompt, task_id=buffer_task_id, noise_std=0.0
                )
            student_teacher_prompt = model.get_prompt(
                task_id=buffer_task_id, batch_size=buf_x.size(0), device=device
            )
            zero_hidden = buf_x.new_zeros(buf_x.size(0), model.context_hidden_dim)
            inferred_buffer_prompt, _ = model.infer_prompt(
                buf_x, update_state=False, hidden_state=zero_hidden
            )
            model.reset_fast_weights(buffer_task_id)
            student_logits, buffer_ctx_logits, _ = model(
                buf_x,
                student_teacher_prompt,
                task_id=buffer_task_id,
                noise_std=config.noise_std,
            )
            rep_buffer = model.get_readout_representation()
            buffer_ctx_targets = torch.full(
                (buf_x.size(0),), buffer_task_id, dtype=torch.long, device=device
            )
            distill = distillation_loss(student_logits, teacher_logits)
            buffer_ctx_loss = context_criterion(buffer_ctx_logits, buffer_ctx_targets)
            buffer_z_match = F.mse_loss(inferred_buffer_prompt, student_teacher_prompt)
            total_loss = (
                task_loss
                + stability.lambda_distill * distill
                + config.lambda_ctx * (ctx_loss + buffer_ctx_loss)
                + config.lambda_z * (z_match + buffer_z_match)
            )

            total_loss.backward()
            global_gate = stability.gate_hparams.global_gate(distill)
            apply_gradient_gates(model, neuron_gates, global_gate)
            optimizer.step()
            model.fast_hebbian_update(y2, task_id=task2_id, representation=rep_task2)
            model.fast_hebbian_update(buf_y, task_id=buffer_task_id, representation=rep_buffer)

            if (batch_idx + 1) % config.log_interval == 0:
                acc = accuracy_from_logits(logits2.detach(), y2)
                ctx_acc = accuracy_from_logits(task_logits2.detach(), ctx_targets)
                stats.append(
                    {
                        "epoch": epoch + 1,
                        "step": batch_idx + 1,
                        "loss": total_loss.item(),
                        "task_loss": task_loss.item(),
                        "distill_loss": distill.item(),
                        "ctx_loss": ctx_loss.item(),
                        "buffer_ctx_loss": buffer_ctx_loss.item(),
                        "z_match": z_match.item(),
                        "buffer_z_match": buffer_z_match.item(),
                        "acc": acc,
                        "ctx_acc": ctx_acc,
                        "global_gate": global_gate.item(),
                        "teacher_prompt_prob": tf_prob,
                    }
                )
    return stats


def _teacher_forcing_prob(config: TaskConfig, epoch_idx: int, total_epochs: int) -> float:
    if total_epochs <= 1:
        return config.teacher_forcing_end
    frac = epoch_idx / max(1, total_epochs - 1)
    return config.teacher_forcing_start + frac * (
        config.teacher_forcing_end - config.teacher_forcing_start
    )


def train_context_module(
    model: SNNClassifier,
    task1_loader,
    task2_loader,
    device: torch.device,
    config: ContextPretrainConfig,
) -> List[Dict[str, float]]:
    model.train()
    model.reset_context_state()
    stats = []
    optimizer = torch.optim.Adam(model.context_parameters(), lr=config.lr)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(config.epochs):
        model.reset_context_state()
        for batch_idx, (batch_x, task_id) in enumerate(
            _mixed_task_batches(task1_loader, task2_loader)
        ):
            batch_x = batch_x.to(device)
            model.reset_fast_weights(task_id)
            task_labels = torch.full(
                (batch_x.size(0),), task_id, dtype=torch.long, device=device
            )
            teacher_prompt = model.get_prompt(task_id=task_id, batch_size=batch_x.size(0), device=device)
            zero_hidden = batch_x.new_zeros(batch_x.size(0), model.context_hidden_dim)
            inferred_prompt, _ = model.infer_prompt(
                batch_x, update_state=False, hidden_state=zero_hidden
            )
            logits, task_logits, _ = model(
                batch_x, teacher_prompt, task_id=task_id, noise_std=config.noise_std
            )
            ctx_loss = criterion(task_logits, task_labels)
            z_loss = F.mse_loss(inferred_prompt, teacher_prompt)
            loss = config.lambda_ctx * ctx_loss + config.lambda_z * z_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (batch_idx + 1) % config.log_interval == 0:
                stats.append(
                    {
                        "epoch": epoch + 1,
                        "step": batch_idx + 1,
                        "ctx_loss": ctx_loss.item(),
                        "z_loss": z_loss.item(),
                        "task_id": task_id,
                    }
                )
    return stats


def _mixed_task_batches(task1_loader, task2_loader):
    it1 = iter(task1_loader)
    it2 = iter(task2_loader)
    while True:
        batch1 = next(it1, None)
        batch2 = next(it2, None)
        if batch1 is None and batch2 is None:
            break
        if batch1 is not None:
            x1, _ = batch1
            yield x1, 0
        if batch2 is not None:
            x2, _ = batch2
            yield x2, 1

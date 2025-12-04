from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from torch import nn

from .data_utils import TaskBuffer
from .models.snn import SNNClassifier
from .utils import GateHyperParams, apply_gradient_gates


@dataclass
class TaskConfig:
    epochs: int = 5
    noise_std: float = 0.1
    log_interval: int = 100
    lambda_ctx: float = 0.1


@dataclass
class StabilityConfig:
    lambda_distill: float = 1.0
    buffer_batch_size: int = 128
    gate_hparams: GateHyperParams = GateHyperParams()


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
        for batch_idx, (batch_x, batch_y) in enumerate(data_loader):
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            prompt = model.get_prompt(task_id=task_id, batch_size=batch_x.size(0), device=device)
            logits, task_logits, _ = model(batch_x, prompt, noise_std=config.noise_std)
            loss_class = criterion(logits, batch_y)
            ctx_targets = torch.full((batch_x.size(0),), task_id, dtype=torch.long, device=device)
            loss_context = context_criterion(task_logits, ctx_targets)
            loss = loss_class + config.lambda_ctx * loss_context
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
                        "acc": acc,
                        "ctx_acc": ctx_acc,
                    }
                )
    return stats


def evaluate(
    model: SNNClassifier,
    data_loader,
    device: torch.device,
    task_id: int,
) -> Tuple[float, float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    context_criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_ctx_loss = 0.0
    total_correct = 0
    total_ctx_correct = 0
    total_samples = 0
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)
            prompt = model.get_prompt(task_id=task_id, batch_size=x.size(0), device=device)
            logits, task_logits, _ = model(x, prompt, noise_std=0.0)
            loss = criterion(logits, y)
            ctx_targets = torch.full((x.size(0),), task_id, dtype=torch.long, device=device)
            ctx_loss = context_criterion(task_logits, ctx_targets)
            total_loss += loss.item() * x.size(0)
            total_ctx_loss += ctx_loss.item() * x.size(0)
            total_correct += (logits.argmax(dim=-1) == y).sum().item()
            total_ctx_correct += (task_logits.argmax(dim=-1) == ctx_targets).sum().item()
            total_samples += x.size(0)
    avg_loss = total_loss / max(1, total_samples)
    avg_ctx_loss = total_ctx_loss / max(1, total_samples)
    acc = total_correct / max(1, total_samples)
    ctx_acc = total_ctx_correct / max(1, total_samples)
    return avg_loss, acc, ctx_acc


def snapshot_teacher(model: SNNClassifier) -> SNNClassifier:
    teacher = deepcopy(model)
    for param in teacher.parameters():
        param.requires_grad_(False)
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
        for batch_idx, (x2, y2) in enumerate(task_loader):
            x2 = x2.to(device)
            y2 = y2.to(device)
            optimizer.zero_grad()

            prompt_task2 = model.get_prompt(task_id=task2_id, batch_size=x2.size(0), device=device)
            logits2, task_logits2, _ = model(x2, prompt_task2, noise_std=config.noise_std)
            task_loss = criterion(logits2, y2)
            ctx_targets = torch.full((x2.size(0),), task2_id, dtype=torch.long, device=device)
            ctx_loss = context_criterion(task_logits2, ctx_targets)

            buf_x, _ = task_buffer.sample(stability.buffer_batch_size)
            buf_x = buf_x.to(device)
            with torch.no_grad():
                teacher_prompt = teacher.get_prompt(
                    task_id=buffer_task_id, batch_size=buf_x.size(0), device=device
                )
                teacher_logits, _, _ = teacher(buf_x, teacher_prompt, noise_std=0.0)
            student_prompt = model.get_prompt(
                task_id=buffer_task_id, batch_size=buf_x.size(0), device=device
            )
            student_logits, buffer_ctx_logits, _ = model(
                buf_x, student_prompt, noise_std=config.noise_std
            )
            buffer_ctx_targets = torch.full(
                (buf_x.size(0),), buffer_task_id, dtype=torch.long, device=device
            )
            distill = distillation_loss(student_logits, teacher_logits)
            buffer_ctx_loss = context_criterion(buffer_ctx_logits, buffer_ctx_targets)
            total_loss = (
                task_loss
                + stability.lambda_distill * distill
                + config.lambda_ctx * (ctx_loss + buffer_ctx_loss)
            )

            total_loss.backward()
            global_gate = stability.gate_hparams.global_gate(distill)
            apply_gradient_gates(model, neuron_gates, global_gate)
            optimizer.step()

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
                        "acc": acc,
                        "ctx_acc": ctx_acc,
                        "buffer_ctx_loss": buffer_ctx_loss.item(),
                        "global_gate": global_gate.item(),
                    }
                )
    return stats

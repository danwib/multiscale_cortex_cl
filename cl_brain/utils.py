from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from torch import Tensor

from .models.snn import SNNClassifier


@dataclass
class GateHyperParams:
    global_beta: float = 2.0
    neuron_gamma: float = 2.0

    def global_gate(self, distill_loss: Tensor) -> Tensor:
        return torch.exp(-self.global_beta * distill_loss.detach())

    def neuron_gate(self, importance: Tensor) -> Tensor:
        return torch.exp(-self.neuron_gamma * importance)


def compute_spike_rate_importance(
    model: SNNClassifier,
    data_loader,
    device: torch.device,
    task_id: int,
) -> List[Tensor]:
    """Average spike rate per neuron under Task-1 data."""
    model.eval()
    totals = [
        torch.zeros(layer.out_features, device=device)
        for layer in model.get_hidden_layers()
    ]
    sample_count = 0
    with torch.no_grad():
        for batch_x, _ in data_loader:
            batch_x = batch_x.to(device)
            model.reset_fast_weights(task_id)
            prompt = model.get_prompt(task_id=task_id, batch_size=batch_x.size(0), device=device)
            _, _, spike_history = model(
                batch_x,
                prompt,
                task_id=task_id,
                return_spike_history=True,
                noise_std=0.0,
            )
            batch_size = batch_x.shape[0]
            sample_count += batch_size
            assert spike_history is not None
            for idx, spikes in enumerate(spike_history):
                totals[idx] += spikes.sum(dim=0)
    importances = []
    denom = sample_count * max(1, model.time_steps)
    for idx, total in enumerate(totals):
        avg_rate = total / denom
        norm = avg_rate / avg_rate.max().clamp_min(1e-6)
        importances.append(norm.detach().clone())
    return importances


def build_neuron_gates(
    importances: List[Tensor],
    gate_hparams: GateHyperParams,
) -> List[Tensor]:
    return [gate_hparams.neuron_gate(imp) for imp in importances]


def apply_gradient_gates(
    model: SNNClassifier,
    neuron_gates: List[Tensor],
    global_gate: Tensor,
) -> None:
    """Apply neuron-wise + global gates to gradients in-place."""
    hidden_layers = model.get_hidden_layers()
    if len(hidden_layers) != len(neuron_gates):
        raise ValueError("Mismatch between layers and neuron gates.")

    for layer, gate_vec in zip(hidden_layers, neuron_gates):
        gate_vec = gate_vec.view(-1, 1).to(layer.linear.weight.device)
        weight = layer.linear.weight
        bias = layer.linear.bias
        if weight.grad is not None:
            weight.grad.mul_(gate_vec).mul_(global_gate)
        if bias is not None and bias.grad is not None:
            bias.grad.mul_(gate_vec.view(-1)).mul_(global_gate)

    for param in model.readout.parameters():
        if param.grad is not None:
            param.grad.mul_(global_gate)
    for module_name in ["context_head", "context_input", "context_rnn", "task_embedding"]:
        module = getattr(model, module_name, None)
        if module is None:
            continue
        for param in module.parameters():
            if param.grad is not None:
                param.grad.mul_(global_gate)

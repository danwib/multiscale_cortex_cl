import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn


class SurrogateSpike(torch.autograd.Function):
    """Piecewise-linear surrogate gradient for spiking neurons."""

    @staticmethod
    def forward(ctx, input: Tensor, slope: float = 1.0) -> Tensor:
        ctx.save_for_backward(input)
        ctx.slope = slope
        return (input > 0).to(input.dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tuple[Tensor, None]:
        (input_,) = ctx.saved_tensors
        slope = ctx.slope
        grad_input = grad_output.clone()
        mask = (1 - (input_.abs() * slope / 2)).clamp_min(0.0)
        return grad_input * mask * slope, None


@dataclass
class LIFState:
    syn: Tensor
    mem: Tensor


class LIFLayer(nn.Module):
    """Simple current-based LIF layer with surrogate gradients."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        tau_mem: float = 20.0,
        tau_syn: float = 5.0,
        v_threshold: float = 1.0,
        spike_slope: float = 1.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.alpha_mem = math.exp(-1.0 / tau_mem)
        self.alpha_syn = math.exp(-1.0 / tau_syn)
        self.v_threshold = v_threshold
        self.spike_slope = spike_slope

    def init_state(self, batch_size: int, device: torch.device) -> LIFState:
        zeros = torch.zeros(batch_size, self.out_features, device=device)
        return LIFState(syn=zeros.clone(), mem=zeros.clone())

    def forward(self, input_t: Tensor, state: LIFState) -> Tuple[Tensor, LIFState]:
        cur = self.linear(input_t)
        syn = self.alpha_syn * state.syn + cur
        mem = self.alpha_mem * state.mem + syn
        spike = SurrogateSpike.apply(mem - self.v_threshold, self.spike_slope)
        mem = mem - spike * self.v_threshold
        return spike, LIFState(syn=syn, mem=mem)


class SNNClassifier(nn.Module):
    """Multi-layer LIF spiking classifier with rate-coded readout."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Sequence[int],
        output_size: int,
        time_steps: int = 10,
        spike_slope: float = 3.0,
    ):
        super().__init__()
        if not hidden_sizes:
            raise ValueError("At least one hidden layer is required.")

        self.input_size = input_size
        self.hidden_sizes = list(hidden_sizes)
        self.output_size = output_size
        self.time_steps = time_steps
        self.hidden_layers = nn.ModuleList()
        prev_size = input_size
        for hidden_size in hidden_sizes:
            self.hidden_layers.append(
                LIFLayer(
                    prev_size,
                    hidden_size,
                    spike_slope=spike_slope,
                )
            )
            prev_size = hidden_size
        self.readout = nn.Linear(prev_size, output_size)

    def forward(
        self,
        x: Tensor,
        return_spike_history: bool = False,
        noise_std: float = 0.0,
    ) -> Tuple[Tensor, Optional[List[Tensor]]]:
        """
        Args:
            x: Batch of images with shape [B, C, H, W] or already flattened.
            return_spike_history: If True, also return total spikes per neuron accumulated over time.
            noise_std: Standard deviation of Gaussian noise applied to inputs each timestep (simple stochastic encoding).
        """

        batch_size = x.shape[0]
        if x.dim() > 2:
            x = x.view(batch_size, -1)
        device = x.device
        states = [layer.init_state(batch_size, device) for layer in self.hidden_layers]
        spike_acc: Optional[List[Tensor]] = None
        if return_spike_history:
            spike_acc = [
                torch.zeros(batch_size, layer.out_features, device=device)
                for layer in self.hidden_layers
            ]

        logits_acc = torch.zeros(batch_size, self.output_size, device=device)
        for _ in range(self.time_steps):
            input_t = x
            if noise_std > 0:
                input_t = input_t + noise_std * torch.randn_like(input_t)
            hidden = input_t
            for idx, layer in enumerate(self.hidden_layers):
                spike, states[idx] = layer(hidden, states[idx])
                hidden = spike
                if spike_acc is not None:
                    spike_acc[idx] += spike
            logits_acc += self.readout(hidden)

        logits = logits_acc / self.time_steps
        return logits, spike_acc

    def get_hidden_layers(self) -> List[LIFLayer]:
        return list(self.hidden_layers)

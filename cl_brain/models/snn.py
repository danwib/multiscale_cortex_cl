import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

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

    def forward(
        self,
        input_t: Tensor,
        state: LIFState,
        context_bias: Optional[Tensor] = None,
    ) -> Tuple[Tensor, LIFState]:
        cur = self.linear(input_t)
        if context_bias is not None:
            cur = cur + context_bias
        syn = self.alpha_syn * state.syn + cur
        mem = self.alpha_mem * state.mem + syn
        spike = SurrogateSpike.apply(mem - self.v_threshold, self.spike_slope)
        mem = mem - spike * self.v_threshold
        return spike, LIFState(syn=syn, mem=mem)


class SNNClassifier(nn.Module):
    """Multi-layer LIF spiking classifier augmented with prompt conditioning."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Sequence[int],
        output_size: int,
        time_steps: int = 10,
        spike_slope: float = 3.0,
        num_tasks: int = 2,
        prompt_dim: int = 32,
        context_hidden_dim: int = 128,
    ):
        super().__init__()
        if not hidden_sizes:
            raise ValueError("At least one hidden layer is required.")

        self.input_size = input_size
        self.hidden_sizes = list(hidden_sizes)
        self.output_size = output_size
        self.time_steps = time_steps
        self.num_tasks = num_tasks
        self.prompt_dim = prompt_dim
        self.context_hidden_dim = context_hidden_dim
        self.hidden_layers = nn.ModuleList()
        self.context_projections = nn.ModuleList()
        prev_size = input_size
        for hidden_size in hidden_sizes:
            self.hidden_layers.append(
                LIFLayer(
                    prev_size,
                    hidden_size,
                    spike_slope=spike_slope,
                )
            )
            self.context_projections.append(nn.Linear(prompt_dim, hidden_size))
            prev_size = hidden_size
        self.readout = nn.Linear(prev_size, output_size)
        self.context_head = nn.Linear(prev_size, num_tasks)
        self.task_embedding = nn.Embedding(num_tasks, prompt_dim)
        for param in self.task_embedding.parameters():
            param.requires_grad_(False)
        self.context_input = nn.Linear(input_size, context_hidden_dim)
        self.context_rnn = ContextRNN(
            input_dim=context_hidden_dim,
            hidden_dim=context_hidden_dim,
            prompt_dim=prompt_dim,
        )
        self._context_hidden: Optional[Tensor] = None

    def forward(
        self,
        x: Tensor,
        prompt: Tensor,
        return_spike_history: bool = False,
        noise_std: float = 0.0,
    ) -> Tuple[Tensor, Tensor, Optional[List[Tensor]]]:
        """
        Args:
            x: Batch of images with shape [B, C, H, W] or already flattened.
            prompt: Prompt/context vectors (z_t) of shape [B, prompt_dim].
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
        context_biases = [proj(prompt) for proj in self.context_projections]
        last_layer_acc = torch.zeros(batch_size, self.hidden_layers[-1].out_features, device=device)
        for _ in range(self.time_steps):
            input_t = x
            if noise_std > 0:
                input_t = input_t + noise_std * torch.randn_like(input_t)
            hidden = input_t
            for idx, layer in enumerate(self.hidden_layers):
                spike, states[idx] = layer(hidden, states[idx], context_bias=context_biases[idx])
                hidden = spike
                if spike_acc is not None:
                    spike_acc[idx] += spike
                if idx == len(self.hidden_layers) - 1:
                    last_layer_acc += spike
            logits_acc += self.readout(hidden)

        logits = logits_acc / self.time_steps
        context_features = last_layer_acc / self.time_steps
        task_logits = self.context_head(context_features)
        return logits, task_logits, spike_acc

    def get_hidden_layers(self) -> List[LIFLayer]:
        return list(self.hidden_layers)

    def get_prompt(
        self,
        task_id: Union[int, Tensor],
        batch_size: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> Tensor:
        """
        Returns prompt embeddings for the provided task IDs.

        Args:
            task_id: Integer task identifier or LongTensor of ids.
            batch_size: Required if task_id is an int.
            device: Device for the generated tensor.
        """
        if isinstance(task_id, int):
            if batch_size is None:
                raise ValueError("batch_size is required when task_id is an int.")
            if device is None:
                device = self.task_embedding.weight.device
            ids = torch.full((batch_size,), task_id, dtype=torch.long, device=device)
        else:
            ids = task_id.to(self.task_embedding.weight.device)
        return self.task_embedding(ids)

    def infer_prompt(
        self,
        x: Tensor,
        update_state: bool = True,
        hidden_state: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Infer a prompt from the current context RNN given an input batch.

        Args:
            x: Batch of images [B, ...].
            update_state: Whether to persist the resulting hidden state internally.
            hidden_state: Optional hidden state override (used for probes).
        Returns:
            Tuple of (prompt, new_hidden_state).
        """
        batch_size = x.shape[0]
        if x.dim() > 2:
            flat = x.view(batch_size, -1)
        else:
            flat = x
        ctx_input = torch.tanh(self.context_input(flat))
        if hidden_state is None:
            if self._context_hidden is None:
                expanded_hidden = ctx_input.new_zeros(batch_size, self.context_hidden_dim)
            else:
                expanded_hidden = self._context_hidden.to(ctx_input.device).unsqueeze(0).expand(
                    batch_size, -1
                )
        else:
            expanded_hidden = hidden_state
            if expanded_hidden.dim() == 2 and expanded_hidden.size(0) == batch_size:
                pass
            elif expanded_hidden.dim() == 1:
                expanded_hidden = expanded_hidden.unsqueeze(0).expand(batch_size, -1)
            else:
                raise ValueError("context hidden_state must be shape [B, H] or [H]")
        prompt, new_hidden = self.context_rnn(ctx_input, expanded_hidden)
        if update_state:
            self._context_hidden = new_hidden[0].detach()
        return prompt, new_hidden

    def reset_context_state(self) -> None:
        self._context_hidden = None

    def backbone_parameters(self):
        for layer in self.hidden_layers:
            for param in layer.linear.parameters():
                yield param
        for param in self.readout.parameters():
            yield param

    def context_parameters(self):
        for module in [self.context_input, self.context_rnn, self.context_head]:
            for param in module.parameters():
                yield param

    def set_backbone_trainable(self, trainable: bool) -> None:
        for param in self.backbone_parameters():
            param.requires_grad_(trainable)

    def set_context_trainable(self, trainable: bool) -> None:
        for param in self.context_parameters():
            param.requires_grad_(trainable)

class ContextRNN(nn.Module):
    """GRU-based context encoder that emits prompt vectors."""

    def __init__(self, input_dim: int, hidden_dim: int, prompt_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gru_cell = nn.GRUCell(input_dim, hidden_dim)
        self.to_prompt = nn.Linear(hidden_dim, prompt_dim)

    def forward(
        self,
        ctx_input: Tensor,
        hidden_state: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor]:
        batch_size = ctx_input.shape[0]
        if hidden_state is None:
            hidden_state = ctx_input.new_zeros(batch_size, self.hidden_dim)
        new_hidden = self.gru_cell(ctx_input, hidden_state)
        prompt = self.to_prompt(new_hidden)
        return prompt, new_hidden

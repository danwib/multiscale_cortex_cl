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
        use_fast_weights: bool = False,
        fast_lr: float = 0.05,
        fast_decay: float = 0.2,
        fast_alpha: float = 1.0,
        fast_task_ids: Optional[Sequence[int]] = None,
        per_task_fast_weights: bool = False,
    ):
        super().__init__()
        if not hidden_sizes:
            raise ValueError("At least one hidden layer is required.")

        self.input_size = input_size
        self.hidden_sizes = list(hidden_sizes)
        self._output_size = output_size
        self.time_steps = time_steps
        self.num_tasks = num_tasks
        self.prompt_dim = prompt_dim
        self.context_hidden_dim = context_hidden_dim
        self.use_fast_weights = use_fast_weights
        self.fast_task_ids = list(fast_task_ids) if fast_task_ids is not None else None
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
        self.readout = FastReadout(
            in_features=prev_size,
            out_features=output_size,
            use_fast_weights=use_fast_weights,
            fast_lr=fast_lr,
            fast_decay=fast_decay,
            fast_alpha=fast_alpha,
            per_task_fast_weights=per_task_fast_weights,
            num_tasks=num_tasks,
            fast_task_ids=self.fast_task_ids,
        )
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
        self._last_readout_input: Optional[Tensor] = None

    @property
    def output_size(self) -> int:
        return self._output_size

    def forward(
        self,
        x: Tensor,
        prompt: Tensor,
        task_id: Optional[int] = None,
        return_spike_history: bool = False,
        noise_std: float = 0.0,
        use_fast_weights: bool = True,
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
            logits_acc += self.readout.slow_forward(hidden)

        logits = logits_acc / self.time_steps
        context_features = last_layer_acc / self.time_steps
        task_logits = self.context_head(context_features)
        fast_enabled = use_fast_weights and self.use_fast_weights
        if fast_enabled:
            fast_logits = self.readout.fast_forward(context_features.detach(), task_id)
            logits = logits + fast_logits
        self._last_readout_input = context_features.detach()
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

    def reset_fast_weights(self, task_id: Optional[int] = None) -> None:
        self.readout.reset_fast_weights(self._resolve_task_id(task_id))

    def fast_hebbian_update(
        self,
        labels: Optional[Tensor],
        task_id: Optional[int] = None,
        representation: Optional[Tensor] = None,
    ) -> None:
        if not self.readout.use_fast_weights:
            return
        if labels is None:
            return
        if representation is None:
            representation = self._last_readout_input
        if representation is None:
            return
        task_idx = self._resolve_task_id(task_id)
        with torch.no_grad():
            targets = torch.zeros(
                labels.size(0), self.output_size, device=labels.device, dtype=representation.dtype
            )
            targets.scatter_(1, labels.unsqueeze(1), 1.0)
        self.readout.hebbian_update(representation.detach(), targets, task_idx)

    def get_readout_representation(self) -> Optional[Tensor]:
        return self._last_readout_input

    def _resolve_task_id(self, task_id: Optional[Union[int, Tensor]]) -> Optional[int]:
        if task_id is None:
            return None
        if isinstance(task_id, Tensor):
            if task_id.numel() == 1:
                return int(task_id.item())
            raise ValueError("Task id tensor must be scalar.")
        return int(task_id)

    def forward_slow_only(
        self,
        x: Tensor,
        prompt: Tensor,
        task_id: Optional[int],
        noise_std: float = 0.0,
    ) -> Tensor:
        logits, _, _ = self(x, prompt, task_id=task_id, noise_std=noise_std, use_fast_weights=False)
        return logits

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


class FastReadout(nn.Module):
    """Readout with optional Hebbian fast weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_fast_weights: bool = False,
        fast_lr: float = 0.1,
        fast_decay: float = 0.0,
        fast_alpha: float = 1.0,
        per_task_fast_weights: bool = False,
        num_tasks: int = 1,
        fast_task_ids: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.use_fast_weights = use_fast_weights
        self.fast_lr = fast_lr
        self.fast_decay = fast_decay
        self.fast_alpha = fast_alpha
        self.per_task_fast_weights = per_task_fast_weights
        self.fast_task_ids = list(fast_task_ids) if fast_task_ids is not None else None
        slots = (
            len(self.fast_task_ids)
            if self.fast_task_ids is not None
            else (num_tasks if per_task_fast_weights else 1)
        )
        self.register_buffer(
            "fast_weights",
            torch.zeros(slots, out_features, in_features),
        )

    def slow_forward(self, x: Tensor) -> Tensor:
        return self.linear(x)

    def fast_forward(self, x: Tensor, task_id: Optional[int]) -> Tensor:
        if not self.use_fast_weights:
            return torch.zeros(x.size(0), self.out_features, device=x.device, dtype=x.dtype)
        slot = self._get_fast_weight_view(task_id)
        if slot is None:
            return torch.zeros(x.size(0), self.out_features, device=x.device, dtype=x.dtype)
        return self.fast_alpha * torch.matmul(x, slot.transpose(0, 1))

    def reset_fast_weights(self, task_id: Optional[int]) -> None:
        if not self.use_fast_weights:
            return
        with torch.no_grad():
            slot = self._get_fast_weight_view(task_id)
            if slot is None:
                if self.fast_task_ids is None:
                    self.fast_weights.zero_()
                return
            slot.zero_()

    def hebbian_update(self, rep: Tensor, targets: Tensor, task_id: Optional[int]) -> None:
        if not self.use_fast_weights:
            return
        rep = rep.unsqueeze(0) if rep.dim() == 1 else rep
        targets = targets.unsqueeze(0) if targets.dim() == 1 else targets
        with torch.no_grad():
            slot = self._get_fast_weight_view(task_id)
            if slot is None:
                return
            slot.mul_(1.0 - self.fast_decay)
            delta = self.fast_lr * targets.t().mm(rep)
            slot.add_(delta)

    def _get_fast_weight_view(self, task_id: Optional[int]) -> Optional[Tensor]:
        if self.fast_task_ids is not None:
            if task_id is None or task_id not in self.fast_task_ids:
                return None
            idx = self.fast_task_ids.index(task_id)
            return self.fast_weights[idx]
        if self.per_task_fast_weights and task_id is not None:
            idx = max(0, min(self.fast_weights.shape[0] - 1, task_id))
            return self.fast_weights[idx]
        return self.fast_weights[0]

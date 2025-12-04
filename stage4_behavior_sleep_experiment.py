import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cl_brain.data_utils import (
    ReplayBuffer,
    get_split_mnist,
    get_task3_parity_dataset,
)
from cl_brain.models.snn import SNNClassifier
from cl_brain.training import evaluate
from cl_brain.utils import (
    GateHyperParams,
    apply_gradient_gates,
    build_neuron_gates,
    compute_spike_rate_importance,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 4 behaviour/sleep schedule")
    parser.add_argument("--stage2-checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--prompt-dim", type=int, default=64)
    parser.add_argument("--context-hidden-dim", type=int, default=256)
    parser.add_argument("--time-steps", type=int, default=10)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-cycles", type=int, default=5)
    parser.add_argument("--behaviour-steps", type=int, default=50)
    parser.add_argument("--sleep-steps", type=int, default=100)
    parser.add_argument("--buffer-size", type=int, default=2000)
    parser.add_argument("--task-sampling-probs", type=str, default="0.4,0.4,0.2")
    parser.add_argument("--task3-support", type=int, default=32)
    parser.add_argument("--task3-query", type=int, default=128)
    parser.add_argument("--fast-lr", type=float, default=0.01)
    parser.add_argument("--fast-decay", type=float, default=0.1)
    parser.add_argument("--fast-alpha", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--lambda-ctx", type=float, default=0.5)
    parser.add_argument("--lambda-z", type=float, default=1.0)
    parser.add_argument("--lambda-distill", type=float, default=2.0)
    parser.add_argument("--buffer-batch", type=int, default=128)
    parser.add_argument("--gate-beta", type=float, default=3.0)
    parser.add_argument("--gate-gamma", type=float, default=3.0)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--metrics-file", type=str, default="stage4_metrics.json")
    parser.add_argument("--sleep-task-weights", type=str, default="1.0,1.0,1.0")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    probs = torch.tensor([float(p) for p in args.task_sampling_probs.split(",")])
    probs = probs / probs.sum()
    sleep_weights = [float(w) for w in args.sleep_task_weights.split(",")]
    assert len(sleep_weights) == 3, "Need three sleep task weights"

    task1_loader, task2_loader = get_split_mnist(args.data_dir, args.batch_size, num_workers=0)
    task3_dataset = get_task3_parity_dataset(args.data_dir, train=True)
    task3_eval_loader = DataLoader(
        get_task3_parity_dataset(args.data_dir, train=False),
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = SNNClassifier(
        input_size=28 * 28,
        hidden_sizes=[args.hidden_size, args.hidden_size],
        output_size=10,
        time_steps=args.time_steps,
        prompt_dim=args.prompt_dim,
        num_tasks=3,
        context_hidden_dim=args.context_hidden_dim,
        use_fast_weights=True,
        fast_lr=args.fast_lr,
        fast_decay=args.fast_decay,
        fast_alpha=args.fast_alpha,
        fast_task_ids=[2],
        per_task_fast_weights=True,
    ).to(device)
    state_dict = torch.load(args.stage2_checkpoint, map_location=device)
    extend_state_dict_for_stage4(state_dict, model)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Warning missing keys: {missing}")
    if unexpected:
        print(f"Warning unexpected keys: {unexpected}")
    model.set_context_trainable(False)

    buffers = {0: ReplayBuffer(args.buffer_size), 1: ReplayBuffer(args.buffer_size), 2: ReplayBuffer(args.buffer_size)}
    gate_hparams = GateHyperParams(global_beta=args.gate_beta, neuron_gamma=args.gate_gamma)
    importances = compute_spike_rate_importance(model, task1_loader, device, task_id=0)
    neuron_gates = build_neuron_gates(importances, gate_hparams)
    metrics = []

    for cycle in range(1, args.num_cycles + 1):
        print(f"\n===== Cycle {cycle} Behaviour =====")
        behaviour_stats = run_behaviour(
            model, task1_loader, task2_loader, task3_dataset, buffers, probs, args, device
        )
        metrics.extend(add_metrics(cycle, "behaviour", behaviour_stats))
        print_phase_summary("Behaviour", behaviour_stats)

        print(f"===== Cycle {cycle} Sleep =====")
        sleep_stats = run_sleep(
            model,
            buffers,
            sleep_weights,
            args,
            device,
            neuron_gates,
            gate_hparams,
            task3_eval_loader,
        )
        metrics.extend(add_metrics(cycle, "sleep", sleep_stats))
        print_phase_summary("Sleep", sleep_stats)

        print(f"===== Cycle {cycle} Evaluation =====")
        eval_stats = evaluate_zero_shot(model, task1_loader, task2_loader, task3_dataset, args, device)
        metrics.extend(add_metrics(cycle, "evaluation", eval_stats))
        print_phase_summary("Evaluation", eval_stats)

    Path(args.metrics_file).write_text(json.dumps(metrics, indent=2))


def run_behaviour(model, task1_loader, task2_loader, task3_dataset, buffers, probs, args, device):
    stats = []
    iterator_task1 = cycle_loader(task1_loader)
    iterator_task2 = cycle_loader(task2_loader)
    for _ in range(args.behaviour_steps):
        task = torch.multinomial(probs, 1).item()
        if task == 0:
            x, y = next(iterator_task1)
            x = x.to(device)
            y = y.to(device)
            with torch.no_grad():
                prompt = model.get_prompt(0, x.size(0), device)
                logits, _, _ = model(x, prompt, task_id=0, noise_std=args.noise_std)
                acc = accuracy_from_logits(logits, y)
            stats.append({"task": 0, "metric": "behaviour_acc", "value": acc})
            buffers[0].add((x[0].cpu(), y[0].cpu(), 0))
        elif task == 1:
            x, y = next(iterator_task2)
            x = x.to(device)
            y = y.to(device)
            with torch.no_grad():
                prompt = model.get_prompt(1, x.size(0), device)
                logits, _, _ = model(x, prompt, task_id=1, noise_std=args.noise_std)
                acc = accuracy_from_logits(logits, y)
            stats.append({"task": 1, "metric": "behaviour_acc", "value": acc})
            buffers[1].add((x[0].cpu(), y[0].cpu(), 1))
        else:
            support_x, support_y, query_x, query_y = sample_episode(task3_dataset, args.task3_support, args.task3_query)
            support_x = support_x.to(device)
            support_y = support_y.to(device)
            query_x = query_x.to(device)
            query_y = query_y.to(device)
            model.reset_fast_weights(2)
            prompt_query = model.get_prompt(2, query_x.size(0), device)
            with torch.no_grad():
                logits_before, _, _ = model(query_x, prompt_query, task_id=2, noise_std=args.noise_std)
                acc_before = accuracy_from_logits(logits_before, query_y)
                support_prompt = model.get_prompt(2, support_x.size(0), device)
                model(support_x, support_prompt, task_id=2, noise_std=args.noise_std)
                model.fast_hebbian_update(support_y, task_id=2)
                logits_after, _, _ = model(query_x, prompt_query, task_id=2, noise_std=args.noise_std)
                acc_after = accuracy_from_logits(logits_after, query_y)
            stats.append({"task": 2, "metric": "behaviour_acc_before", "value": acc_before})
            stats.append({"task": 2, "metric": "behaviour_acc_after", "value": acc_after})
            buffers[2].add((support_x[0].cpu(), support_y[0].cpu(), 2))
    return stats


def run_sleep(
    model,
    buffers,
    sleep_weights,
    args,
    device,
    neuron_gates,
    gate_hparams,
    task3_eval_loader,
):
    stats = []
    optimizer = torch.optim.Adam(model.backbone_parameters(), lr=args.lr)
    for step in range(args.sleep_steps):
        losses = []
        for task_id in range(3):
            batch = buffers[task_id].sample(args.buffer_batch)
            if batch is None:
                continue
            batch_x, batch_y, _ = batch
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            model.reset_fast_weights(task_id)
            prompt = model.get_prompt(task_id, batch_x.size(0), device)
            logits, _, _ = model(
                batch_x,
                prompt,
                task_id=task_id,
                noise_std=args.noise_std,
                use_fast_weights=False,
            )
            loss = torch.nn.functional.cross_entropy(logits, batch_y)
            losses.append(sleep_weights[task_id] * loss)
        if not losses:
            continue
        total_loss = sum(losses) / len(losses)
        optimizer.zero_grad()
        total_loss.backward()
        global_gate = gate_hparams.global_gate(total_loss.detach())
        apply_gradient_gates(model, neuron_gates, global_gate)
        optimizer.step()
        if (step + 1) % args.log_interval == 0:
            _, eval_acc = evaluate_task3(
                model, task3_eval_loader, device, args, use_fast_weights=False
            )
            stats.append({"task": 2, "metric": "sleep_eval_acc", "value": eval_acc})
    return stats


def evaluate_zero_shot(model, task1_loader, task2_loader, task3_dataset, args, device):
    stats = []
    for task_id, loader in zip([0, 1], [task1_loader, task2_loader]):
        _, acc, _ = evaluate(
            model,
            loader,
            device,
            task_id,
            use_self_prompt=False,
            use_fast_weights=False,
        )
        stats.append({"task": task_id, "metric": "zero_shot_acc", "value": acc})
    task3_loader = DataLoader(task3_dataset, batch_size=args.batch_size, shuffle=False)
    _, acc = evaluate_task3(model, task3_loader, device, args, use_fast_weights=False)
    stats.append({"task": 2, "metric": "zero_shot_acc", "value": acc})
    return stats


def evaluate_task3(model, loader, device, args, use_fast_weights=True):
    model.eval()
    total_acc = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            prompt = model.get_prompt(2, x.size(0), device)
            logits, _, _ = model(
                x,
                prompt,
                task_id=2,
                noise_std=args.noise_std,
                use_fast_weights=use_fast_weights,
            )
            total_acc += (logits.argmax(dim=-1) == y).float().sum().item()
            total += x.size(0)
    return 0.0, total_acc / total if total > 0 else 0.0


def sample_episode(dataset, support_size, query_size):
    total = support_size + query_size
    indices = torch.randperm(len(dataset))[:total]
    support_idx = indices[:support_size]
    query_idx = indices[support_size:]
    support = [dataset[i] for i in support_idx]
    query = [dataset[i] for i in query_idx]
    support_x = torch.stack([s[0] for s in support])
    support_y = torch.tensor([s[1] for s in support], dtype=torch.long)
    query_x = torch.stack([q[0] for q in query])
    query_y = torch.tensor([q[1] for q in query], dtype=torch.long)
    return support_x, support_y, query_x, query_y


def cycle_loader(loader):
    while True:
        for batch in loader:
            yield batch


def accuracy_from_logits(logits, targets):
    return (logits.argmax(dim=-1) == targets).float().mean().item()


def add_metrics(cycle, phase, stats):
    return [
        {
            "cycle": cycle,
            "phase": phase,
            "task": stat.get("task", -1),
            "metric": stat.get("metric", ""),
            "value": stat.get("value", 0.0),
        }
        for stat in stats
    ]


def print_phase_summary(phase, stats):
    if not stats:
        print(f"[{phase}] No data")
        return
    grouped = {}
    for stat in stats:
        key = (stat.get("task"), stat.get("metric"))
        grouped.setdefault(key, []).append(stat.get("value", 0.0))
    print(f"[{phase}] Summary:")
    for (task, metric), values in grouped.items():
        avg = sum(values) / len(values)
        print(f"  task={task} metric={metric} mean={avg:.4f}")


def extend_state_dict_for_stage4(state_dict, model):
    def pad_or_trim(key, target_shape):
        if key not in state_dict:
            return
        tensor = state_dict[key]
        if tensor.shape == target_shape:
            return
        if tensor.shape[0] < target_shape[0]:
            pad_shape = (target_shape[0] - tensor.shape[0],) + tensor.shape[1:]
            pad = torch.zeros(pad_shape, device=tensor.device)
            state_dict[key] = torch.cat([tensor, pad], dim=0)
        else:
            state_dict[key] = tensor[: target_shape[0]]

    pad_or_trim("task_embedding.weight", model.task_embedding.weight.shape)
    pad_or_trim("context_head.weight", model.context_head.weight.shape)
    pad_or_trim("context_head.bias", model.context_head.bias.shape)
    pad_or_trim("readout.fast_weights", model.readout.fast_weights.shape)


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

import torch

from cl_brain.data_utils import build_task_buffer, get_split_mnist
from cl_brain.models.snn import SNNClassifier
from cl_brain.training import (
    StabilityConfig,
    TaskConfig,
    evaluate,
    snapshot_teacher,
    train_task,
    train_task2_with_stability,
)
from cl_brain.utils import GateHyperParams, build_neuron_gates, compute_spike_rate_importance


def parse_args():
    parser = argparse.ArgumentParser(description="Stage-0 SNN continual learning baseline")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs-task1", type=int, default=5)
    parser.add_argument("--epochs-task2", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--time-steps", type=int, default=10)
    parser.add_argument("--noise-std", type=float, default=0.025)
    parser.add_argument("--buffer-samples", type=int, default=1000)
    parser.add_argument("--buffer-batch", type=int, default=256)
    parser.add_argument("--lambda-distill", type=float, default=2)
    parser.add_argument("--gate-beta", type=float, default=3.0)
    parser.add_argument("--gate-gamma", type=float, default=3.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--save-dir", type=str, default="./artifacts")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    task1_loader, task2_loader = get_split_mnist(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
    )

    model = SNNClassifier(
        input_size=28 * 28,
        hidden_sizes=[args.hidden_size, args.hidden_size],
        output_size=10,
        time_steps=args.time_steps,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    task1_config = TaskConfig(
        epochs=args.epochs_task1,
        noise_std=args.noise_std,
        log_interval=args.log_interval,
    )
    print("Training Task 1...")
    train_task(model, task1_loader, device, optimizer, task1_config)
    task1_metrics = evaluate(model, task1_loader, device)
    print(f"Task 1 evaluation: loss={task1_metrics[0]:.4f}, acc={task1_metrics[1]*100:.2f}%")

    print("Building Task-1 buffer and neuron importance estimates...")
    task1_labels = list(range(5))
    samples_per_class = max(1, args.buffer_samples // len(task1_labels))
    buffer = build_task_buffer(
        dataset=task1_loader.dataset,
        samples_per_class=samples_per_class,
        class_labels=task1_labels,
        device=device,
    )
    importances = compute_spike_rate_importance(model, task1_loader, device)
    gate_hparams = GateHyperParams(
        global_beta=args.gate_beta,
        neuron_gamma=args.gate_gamma,
    )
    neuron_gates = build_neuron_gates(importances, gate_hparams)

    teacher = snapshot_teacher(model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    task2_config = TaskConfig(
        epochs=args.epochs_task2,
        noise_std=args.noise_std,
        log_interval=args.log_interval,
    )
    stability = StabilityConfig(
        lambda_distill=args.lambda_distill,
        buffer_batch_size=args.buffer_batch,
        gate_hparams=gate_hparams,
    )
    print("Training Task 2 with stability regularization...")
    train_task2_with_stability(
        model=model,
        teacher=teacher,
        task_loader=task2_loader,
        task_buffer=buffer,
        device=device,
        optimizer=optimizer,
        config=task2_config,
        stability=stability,
        neuron_gates=neuron_gates,
    )
    task2_metrics = evaluate(model, task2_loader, device)
    task1_after_metrics = evaluate(model, task1_loader, device)
    print(f"Task 2 loss={task2_metrics[0]:.4f}, acc={task2_metrics[1]*100:.2f}%")
    print(f"Task 1 after Task 2 loss={task1_after_metrics[0]:.4f}, acc={task1_after_metrics[1]*100:.2f}%")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_dir / "stage0_model.pt")
    report = {
        "task1_metrics": task1_metrics,
        "task1_after_task2": task1_after_metrics,
        "task2_metrics": task2_metrics,
    }
    with (save_dir / "metrics.json").open("w") as f:
        json.dump(report, f, indent=2)
    print(f"Artifacts stored in {save_dir.resolve()}")


if __name__ == "__main__":
    main()

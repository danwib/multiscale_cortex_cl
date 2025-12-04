import argparse
import json
from pathlib import Path

import torch

from cl_brain.data_utils import build_task_buffer, get_split_mnist
from cl_brain.models.snn import SNNClassifier
from cl_brain.training import (
    StabilityConfig,
    TaskConfig,
    ContextPretrainConfig,
    evaluate,
    snapshot_teacher,
    train_task,
    train_task2_with_stability,
    train_context_module,
)
from cl_brain.utils import GateHyperParams, build_neuron_gates, compute_spike_rate_importance


def parse_args():
    parser = argparse.ArgumentParser(description="Stage-2 self-prompted SNN continual learner")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs-task1", type=int, default=5)
    parser.add_argument("--epochs-task2", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--time-steps", type=int, default=10)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--buffer-samples", type=int, default=500)
    parser.add_argument("--buffer-batch", type=int, default=256)
    parser.add_argument("--lambda-distill", type=float, default=2.0)
    parser.add_argument("--lambda-ctx", type=float, default=0.5)
    parser.add_argument("--lambda-z", type=float, default=1.0)
    parser.add_argument("--gate-beta", type=float, default=3.0)
    parser.add_argument("--gate-gamma", type=float, default=3.0)
    parser.add_argument("--prompt-dim", type=int, default=64)
    parser.add_argument("--context-hidden-dim", type=int, default=256)
    parser.add_argument("--use-fast-weights", action="store_true")
    parser.add_argument("--fast-lr", type=float, default=0.05)
    parser.add_argument("--fast-decay", type=float, default=0.2)
    parser.add_argument("--fast-per-task", action="store_true")
    parser.add_argument("--init-checkpoint", type=str, default=None)
    parser.add_argument("--context-checkpoint", type=str, default=None)
    parser.add_argument("--skip-context-pretrain", action="store_true")
    parser.add_argument("--context-pretrain-epochs", type=int, default=5)
    parser.add_argument("--context-pretrain-lr", type=float, default=1e-3)
    parser.add_argument("--context-pretrain-lambda-ctx", type=float, default=0.5)
    parser.add_argument("--context-pretrain-lambda-z", type=float, default=1.0)
    parser.add_argument("--context-pretrain-noise", type=float, default=0.0)
    parser.add_argument("--context-log-interval", type=int, default=100)
    parser.add_argument("--save-context-checkpoint", type=str, default=None)
    parser.add_argument("--save-full-checkpoint", type=str, default=None)
    parser.add_argument("--teacher-forcing-start", type=float, default=1.0)
    parser.add_argument("--teacher-forcing-end", type=float, default=0.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--save-dir", type=str, default="./artifacts")
    parser.add_argument("--context-prime-steps", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.use_fast_weights and not args.fast_per_task:
        args.fast_per_task = True
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    task1_loader, task2_loader = get_split_mnist(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=0,
    )

    model = SNNClassifier(
        input_size=28 * 28,
        hidden_sizes=[args.hidden_size, args.hidden_size],
        output_size=10,
        time_steps=args.time_steps,
        prompt_dim=args.prompt_dim,
        num_tasks=2,
        context_hidden_dim=args.context_hidden_dim,
        use_fast_weights=args.use_fast_weights,
        fast_lr=args.fast_lr,
        fast_decay=args.fast_decay,
        per_task_fast_weights=args.fast_per_task,
    ).to(device)

    if args.context_checkpoint:
        state_dict = torch.load(args.context_checkpoint, map_location=device)
        model.load_state_dict(state_dict, strict=False)
    elif args.init_checkpoint:
        state_dict = torch.load(args.init_checkpoint, map_location=device)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"Warning: missing keys when loading init checkpoint: {missing}")
        if unexpected:
            print(f"Warning: unexpected keys when loading init checkpoint: {unexpected}")

    if not args.skip_context_pretrain and args.context_pretrain_epochs > 0:
        print("Running offline context pretraining phase...")
        model.set_backbone_trainable(False)
        model.set_context_trainable(True)
        pre_config = ContextPretrainConfig(
            epochs=args.context_pretrain_epochs,
            noise_std=args.context_pretrain_noise,
            lambda_ctx=args.context_pretrain_lambda_ctx,
            lambda_z=args.context_pretrain_lambda_z,
            lr=args.context_pretrain_lr,
            log_interval=args.context_log_interval,
        )
        train_context_module(model, task1_loader, task2_loader, device, pre_config)
        if args.save_context_checkpoint:
            ckpt_path = Path(args.save_context_checkpoint)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)
            print(f"Saved context-pretrained checkpoint to {ckpt_path}")

    model.set_context_trainable(False)
    model.set_backbone_trainable(True)
    optimizer = torch.optim.Adam(model.backbone_parameters(), lr=args.lr)

    task1_config = TaskConfig(
        epochs=args.epochs_task1,
        noise_std=args.noise_std,
        log_interval=args.log_interval,
        lambda_ctx=args.lambda_ctx,
        lambda_z=args.lambda_z,
        teacher_forcing_start=1.0,
        teacher_forcing_end=1.0,
        use_teacher_prompts_only=True,
    )
    print("Training Task 1 with teacher-forced prompts...")
    train_task(model, task1_loader, device, optimizer, task1_config, task_id=0)
    task1_teacher_metrics = evaluate(model, task1_loader, device, task_id=0, use_self_prompt=False)
    task1_self_metrics = evaluate(model, task1_loader, device, task_id=0, use_self_prompt=True)
    print_metrics("Task 1 eval (teacher prompts)", task1_teacher_metrics)
    print_metrics("Task 1 eval (self prompts)", task1_self_metrics)

    print("Building Task-1 buffer and neuron importance estimates...")
    task1_labels = list(range(5))
    samples_per_class = max(1, args.buffer_samples // len(task1_labels))
    buffer = build_task_buffer(
        dataset=task1_loader.dataset,
        samples_per_class=samples_per_class,
        class_labels=task1_labels,
        device=device,
    )
    importances = compute_spike_rate_importance(model, task1_loader, device, task_id=0)
    gate_hparams = GateHyperParams(
        global_beta=args.gate_beta,
        neuron_gamma=args.gate_gamma,
    )
    neuron_gates = build_neuron_gates(importances, gate_hparams)

    teacher = snapshot_teacher(model).to(device)
    optimizer = torch.optim.Adam(model.backbone_parameters(), lr=args.lr)
    task2_config = TaskConfig(
        epochs=args.epochs_task2,
        noise_std=args.noise_std,
        log_interval=args.log_interval,
        lambda_ctx=args.lambda_ctx,
        lambda_z=args.lambda_z,
        teacher_forcing_start=1.0,
        teacher_forcing_end=1.0,
        use_teacher_prompts_only=True,
    )
    stability = StabilityConfig(
        lambda_distill=args.lambda_distill,
        buffer_batch_size=args.buffer_batch,
        gate_hparams=gate_hparams,
    )
    print("Training Task 2 with stability, distillation, and scheduled self-prompting...")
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
        task2_id=1,
        buffer_task_id=0,
    )
    task2_teacher_metrics = evaluate(model, task2_loader, device, task_id=1, use_self_prompt=False)
    task2_self_metrics = evaluate(model, task2_loader, device, task_id=1, use_self_prompt=True)
    task1_after_teacher = evaluate(model, task1_loader, device, task_id=0, use_self_prompt=False)
    task1_after_self = evaluate(model, task1_loader, device, task_id=0, use_self_prompt=True)
    print_metrics("Task 2 eval (teacher prompts)", task2_teacher_metrics)
    print_metrics("Task 2 eval (self prompts)", task2_self_metrics)
    print_metrics("Task 1 after Task 2 (teacher prompts)", task1_after_teacher)
    print_metrics("Task 1 after Task 2 (self prompts)", task1_after_self)
    log_prompt_diagnostics(model, task1_loader, device, task_id=0, label="Task 1")
    log_prompt_diagnostics(model, task2_loader, device, task_id=1, label="Task 2")

    run_context_probe(model, task1_loader, task2_loader, device, args.context_prime_steps)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_dir / "stage2_model.pt")
    report = {
        "task1_teacher": task1_teacher_metrics,
        "task1_self": task1_self_metrics,
        "task2_teacher": task2_teacher_metrics,
        "task2_self": task2_self_metrics,
        "task1_after_teacher": task1_after_teacher,
        "task1_after_self": task1_after_self,
    }
    with (save_dir / "metrics.json").open("w") as f:
        json.dump(report, f, indent=2)
    print(f"Artifacts stored in {save_dir.resolve()}")
    if args.save_full_checkpoint:
        ckpt_path = Path(args.save_full_checkpoint)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved full Stage-2 checkpoint to {ckpt_path}")


def print_metrics(prefix, metrics):
    loss, acc, ctx_acc = metrics
    print(f"{prefix}: loss={loss:.4f}, acc={acc*100:.2f}%, context_acc={ctx_acc*100:.2f}%")


def run_context_probe(model, task1_loader, task2_loader, device, prime_steps):
    """Demonstrate that self-prompted context changes behaviour after different histories."""
    model.eval()
    with torch.no_grad():
        sample = next(iter(task1_loader))[0][:1].to(device)
        logits_t1_ctx, ctx_pred_t1 = _prime_and_run(
            model, task1_loader, sample, device, prime_steps, task_id=0
        )
        logits_t2_ctx, ctx_pred_t2 = _prime_and_run(
            model, task2_loader, sample, device, prime_steps, task_id=1
        )
        diff = (logits_t1_ctx - logits_t2_ctx).abs().mean().item()
        print(
            "[Context probe] Same Task-1 sample after priming with Task 1 vs Task 2 -> "
            f"mean |Δlogits|={diff:.4f}, ctx preds=({ctx_pred_t1}, {ctx_pred_t2})"
        )


def _prime_and_run(model, loader, sample, device, steps, task_id):
    iterator = iter(loader)
    model.reset_context_state()
    for _ in range(steps):
        try:
            x, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            x, _ = next(iterator)
        x = x.to(device)
        model.reset_fast_weights(task_id)
        prompt, _ = model.infer_prompt(x, update_state=True)
        model(x, prompt, task_id=task_id, noise_std=0.0)
    prompt_sample, _ = model.infer_prompt(sample, update_state=True)
    model.reset_fast_weights(task_id)
    logits, ctx_logits, _ = model(sample, prompt_sample, task_id=task_id, noise_std=0.0)
    ctx_pred = ctx_logits.argmax(dim=-1).item()
    return logits, ctx_pred


def log_prompt_diagnostics(model, loader, device, task_id: int, label: str):
    """Report z-distance stats and context confusion under self prompts."""
    model.eval()
    model.reset_context_state()
    distances = []
    confusion = torch.zeros(model.num_tasks, model.num_tasks, dtype=torch.long)
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            model.reset_fast_weights(task_id)
            teacher_prompt = model.get_prompt(task_id=task_id, batch_size=x.size(0), device=device)
            inferred_prompt, _ = model.infer_prompt(x, update_state=True)
            dist = (inferred_prompt - teacher_prompt).norm(dim=1).cpu()
            distances.append(dist)
            _, ctx_logits, _ = model(
                x, inferred_prompt, task_id=task_id, noise_std=0.0
            )
            preds = ctx_logits.argmax(dim=-1).cpu()
            for pred in preds:
                confusion[task_id, pred.item()] += 1
    if distances:
        dist_cat = torch.cat(distances)
        mean_dist = dist_cat.mean().item()
        std_dist = dist_cat.std(unbiased=False).item()
    else:
        mean_dist = float("nan")
        std_dist = float("nan")
    print(
        f"[Diagnostics] {label}: ||z_infer - z_task|| mean={mean_dist:.4f}, std={std_dist:.4f}"
    )
    total = confusion[task_id].sum().item()
    if total > 0:
        probs = confusion[task_id].float() / total
        print(
            f"[Diagnostics] {label}: context confusion row (self prompts) = "
            f"{probs.tolist()}"
        )


if __name__ == "__main__":
    main()

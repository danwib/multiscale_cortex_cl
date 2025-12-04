import argparse
from pathlib import Path
from copy import deepcopy

import torch

from cl_brain.models.snn import SNNClassifier
from cl_brain.data_utils import get_split_mnist, build_task_buffer
from cl_brain.training import (
    ContextPretrainConfig,
    StabilityConfig,
    TaskConfig,
    evaluate,
    snapshot_teacher,
    train_context_module,
    train_task,
    train_task2_with_stability,
)
from cl_brain.utils import GateHyperParams, build_neuron_gates, compute_spike_rate_importance


def parse_args():
    parser = argparse.ArgumentParser(description="Stage-3 fast-weight experiment runner")
    parser.add_argument("--init-checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--prompt-dim", type=int, default=64)
    parser.add_argument("--context-hidden-dim", type=int, default=256)
    parser.add_argument("--time-steps", type=int, default=10)
    parser.add_argument("--epochs-task1", type=int, default=5)
    parser.add_argument("--epochs-task2", type=int, default=5)
    parser.add_argument("--context-pretrain-epochs", type=int, default=5)
    parser.add_argument("--context-pretrain-lr", type=float, default=1e-3)
    parser.add_argument("--context-pretrain-lambda-ctx", type=float, default=0.5)
    parser.add_argument("--context-pretrain-lambda-z", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--lambda-ctx", type=float, default=0.5)
    parser.add_argument("--lambda-z", type=float, default=1.0)
    parser.add_argument("--lambda-distill", type=float, default=2.0)
    parser.add_argument("--buffer-samples", type=int, default=500)
    parser.add_argument("--buffer-batch", type=int, default=256)
    parser.add_argument("--gate-beta", type=float, default=3.0)
    parser.add_argument("--gate-gamma", type=float, default=3.0)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--fast-lr", type=float, default=0.05)
    parser.add_argument("--fast-decay", type=float, default=0.2)
    parser.add_argument(
        "--fast-lr-grid",
        type=str,
        default=None,
        help="Comma-separated list of fast learning rates to sweep (overrides fast-lr)",
    )
    parser.add_argument(
        "--fast-decay-grid",
        type=str,
        default=None,
        help="Comma-separated list of fast decay values to sweep (overrides fast-decay)",
    )
    parser.add_argument("--fast-per-task", action="store_true")
    parser.add_argument("--context-prime-steps", type=int, default=3)
    parser.add_argument("--support-batch-size", type=int, default=64)
    parser.add_argument("--run-baseline", action="store_true", help="include run without fast weights")
    parser.add_argument("--use-fast-weights", dest="run_fast", action="store_true")
    parser.add_argument("--skip-fast-weights", dest="run_fast", action="store_false")
    parser.set_defaults(run_fast=True)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    task1_loader, task2_loader = get_split_mnist(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=0,
    )

    configs = []
    if args.run_baseline:
        configs.append({"name": "baseline", "use_fast": False})
    if args.run_fast:
        lr_values = [args.fast_lr]
        decay_values = [args.fast_decay]
        if args.fast_lr_grid:
            lr_values = [float(x) for x in args.fast_lr_grid.split(",")]
        if args.fast_decay_grid:
            decay_values = [float(x) for x in args.fast_decay_grid.split(",")]
        for lr in lr_values:
            for decay in decay_values:
                configs.append(
                    {
                        "name": f"fast_lr{lr}_decay{decay}",
                        "use_fast": True,
                        "fast_lr": lr,
                        "fast_decay": decay,
                        "fast_per_task": True,
                    }
                )

    for cfg in configs:
        print(f"\n=== Running config: {cfg['name']} ===")
        model = SNNClassifier(
            input_size=28 * 28,
            hidden_sizes=[args.hidden_size, args.hidden_size],
            output_size=10,
            time_steps=args.time_steps,
            prompt_dim=args.prompt_dim,
            context_hidden_dim=args.context_hidden_dim,
            use_fast_weights=cfg.get("use_fast", False),
            fast_lr=cfg.get("fast_lr", 0.0),
            fast_decay=cfg.get("fast_decay", 0.0),
            per_task_fast_weights=cfg.get("fast_per_task", False),
        ).to(device)
        state_dict = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(state_dict, strict=False)

        if args.context_pretrain_epochs > 0:
            model.set_backbone_trainable(False)
            model.set_context_trainable(True)
            pre_cfg = ContextPretrainConfig(
                epochs=args.context_pretrain_epochs,
                noise_std=0.0,
                lambda_ctx=args.context_pretrain_lambda_ctx,
                lambda_z=args.context_pretrain_lambda_z,
                lr=args.context_pretrain_lr,
                log_interval=args.log_interval,
            )
            train_context_module(model, task1_loader, task2_loader, device, pre_cfg)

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
        train_task(model, task1_loader, device, optimizer, task1_config, task_id=0)
        task1_teacher = evaluate(model, task1_loader, device, task_id=0, use_self_prompt=False)
        task1_self = evaluate(model, task1_loader, device, task_id=0, use_self_prompt=True)
        print_metric("Task1 teacher", task1_teacher)
        print_metric("Task1 self", task1_self)

        buffer = build_task_buffer(
            dataset=task1_loader.dataset,
            samples_per_class=args.buffer_samples // 5,
            class_labels=list(range(5)),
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

        task2_teacher = evaluate(model, task2_loader, device, task_id=1, use_self_prompt=False)
        task2_self = evaluate(model, task2_loader, device, task_id=1, use_self_prompt=True)
        task1_after_teacher = evaluate(model, task1_loader, device, task_id=0, use_self_prompt=False)
        task1_after_self = evaluate(model, task1_loader, device, task_id=0, use_self_prompt=True)
        print_metric("Task2 teacher", task2_teacher)
        print_metric("Task2 self", task2_self)
        print_metric("Task1 after teacher", task1_after_teacher)
        print_metric("Task1 after self", task1_after_self)

        log_prompt_diagnostics(model, task1_loader, device, task_id=0, label=f"{cfg['name']} Task1")
        log_prompt_diagnostics(model, task2_loader, device, task_id=1, label=f"{cfg['name']} Task2")

        run_context_probe(
            model,
            task1_loader,
            task2_loader,
            device,
            args.context_prime_steps,
            label=cfg["name"],
        )
        fast_probe(model, task1_loader, device, task_id=0)
        fast_probe(model, task2_loader, device, task_id=1)


def fast_probe(model, loader, device, task_id: int):
    if not model.readout.use_fast_weights:
        print(f"Fast probe task {task_id}: fast weights disabled")
        return
    model.eval()
    batch_support = next(iter(loader))
    support_x, support_y = batch_support[0][:32].to(device), batch_support[1][:32].to(device)
    batch_eval = next(iter(loader))
    eval_x, eval_y = batch_eval[0][:64].to(device), batch_eval[1][:64].to(device)
    model.reset_fast_weights(task_id)
    z_task = model.get_prompt(task_id=task_id, batch_size=eval_x.size(0), device=device)
    with torch.no_grad():
        logits_before, _, _ = model(eval_x, z_task, task_id=task_id, noise_std=0.0)
        acc_before = accuracy_from_logits(logits_before, eval_y)
        model.reset_fast_weights(task_id)
        prompt_support = model.get_prompt(task_id=task_id, batch_size=support_x.size(0), device=device)
        model(support_x, prompt_support, task_id=task_id, noise_std=0.0)
        model.fast_hebbian_update(support_y, task_id=task_id)
        logits_after, _, _ = model(eval_x, z_task, task_id=task_id, noise_std=0.0)
        acc_after = accuracy_from_logits(logits_after, eval_y)
    print(
        f"Fast probe task {task_id}: acc before={acc_before*100:.2f}% acc after={acc_after*100:.2f}%"
    )


def accuracy_from_logits(logits, targets):
    preds = logits.argmax(dim=-1)
    return (preds == targets).float().mean().item()


def print_metric(name, metrics):
    loss, acc, ctx_acc = metrics
    print(f"{name}: loss={loss:.4f}, acc={acc*100:.2f}%, ctx_acc={ctx_acc*100:.2f}%")


def log_prompt_diagnostics(model, loader, device, task_id: int, label: str):
    model.eval()
    model.reset_context_state()
    distances = []
    confusion = torch.zeros(model.readout.out_features, model.readout.out_features, dtype=torch.long)
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            model.reset_fast_weights(task_id)
            teacher_prompt = model.get_prompt(task_id=task_id, batch_size=x.size(0), device=device)
            inferred_prompt, _ = model.infer_prompt(x, update_state=True)
            dist = (inferred_prompt - teacher_prompt).norm(dim=1).cpu()
            distances.append(dist)
            _, ctx_logits, _ = model(x, inferred_prompt, task_id=task_id, noise_std=0.0)
            preds = ctx_logits.argmax(dim=-1).cpu()
            for pred in preds:
                confusion[task_id, pred.item()] += 1
    if distances:
        dist_cat = torch.cat(distances)
        print(
            f"[Diagnostics] {label}: ||z_infer-z_task|| mean={dist_cat.mean():.4f}, std={dist_cat.std(unbiased=False):.4f}"
        )
    total = confusion[task_id].sum().item()
    if total:
        probs = confusion[task_id].float() / total
        print(f"[Diagnostics] {label}: context confusion row={probs.tolist()}")


def run_context_probe(model, task1_loader, task2_loader, device, prime_steps, label):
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
            f"[Context probe][{label}] same Task-1 sample -> mean |Δlogits|={diff:.4f}, ctx preds=({ctx_pred_t1}, {ctx_pred_t2})"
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


if __name__ == "__main__":
    main()

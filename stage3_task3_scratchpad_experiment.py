import argparse
from pathlib import Path

import torch

from cl_brain.data_utils import get_split_mnist, get_task3_parity_dataset
from cl_brain.models.snn import SNNClassifier
from cl_brain.training import ContextPretrainConfig, evaluate, train_context_module


def parse_args():
    parser = argparse.ArgumentParser(description="Stage-3b Task-3 scratchpad experiment")
    parser.add_argument("--stage2-checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--prompt-dim", type=int, default=64)
    parser.add_argument("--context-hidden-dim", type=int, default=256)
    parser.add_argument("--time-steps", type=int, default=10)
    parser.add_argument("--context-pretrain-epochs", type=int, default=0)
    parser.add_argument("--context-pretrain-lr", type=float, default=1e-3)
    parser.add_argument("--context-pretrain-lambda-ctx", type=float, default=0.5)
    parser.add_argument("--context-pretrain-lambda-z", type=float, default=1.0)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--support-size", type=int, default=32)
    parser.add_argument("--query-size", type=int, default=128)
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--fast-lr", type=float, default=0.01)
    parser.add_argument("--fast-decay", type=float, default=0.1)
    parser.add_argument("--fast-alpha", type=float, default=0.5)
    parser.add_argument("--run-baseline", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    task1_loader, task2_loader = get_split_mnist(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=0,
    )
    task3_train = get_task3_parity_dataset(args.data_dir, train=True)
    task3_test = get_task3_parity_dataset(args.data_dir, train=False)

    configs = []
    if args.run_baseline:
        configs.append({"name": "baseline", "use_fast": False})
    configs.append(
        {
            "name": "scratchpad",
            "use_fast": True,
            "fast_lr": args.fast_lr,
            "fast_decay": args.fast_decay,
            "fast_alpha": args.fast_alpha,
        }
    )

    for cfg in configs:
        print(f"\n=== Config: {cfg['name']} ===")
        model = SNNClassifier(
            input_size=28 * 28,
            hidden_sizes=[args.hidden_size, args.hidden_size],
            output_size=10,
            time_steps=args.time_steps,
            prompt_dim=args.prompt_dim,
            num_tasks=3,
            context_hidden_dim=args.context_hidden_dim,
            use_fast_weights=cfg.get("use_fast", False),
            fast_lr=cfg.get("fast_lr", 0.0),
            fast_decay=cfg.get("fast_decay", 0.0),
            fast_alpha=cfg.get("fast_alpha", 1.0),
            fast_task_ids=[2] if cfg.get("use_fast", False) else None,
            per_task_fast_weights=cfg.get("use_fast", False),
        ).to(device)
        state_dict = torch.load(args.stage2_checkpoint, map_location=device)
        extend_state_dict_for_task3(state_dict, model)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"Warning missing keys: {missing}")
        if unexpected:
            print(f"Warning unexpected keys: {unexpected}")

        if args.context_pretrain_epochs > 0:
            model.set_backbone_trainable(False)
            model.set_context_trainable(True)
            pre_cfg = ContextPretrainConfig(
                epochs=args.context_pretrain_epochs,
                noise_std=0.0,
                lambda_ctx=args.context_pretrain_lambda_ctx,
                lambda_z=args.context_pretrain_lambda_z,
                lr=args.context_pretrain_lr,
                log_interval=50,
            )
            train_context_module(model, task1_loader, task2_loader, device, pre_cfg)

        freeze_all(model)
        run_task3_episodes(model, task3_train, device, args, cfg)
        evaluate_old_tasks(model, task1_loader, task2_loader, device)
        task3_generalization(model, task3_test, device, args)


def freeze_all(model: SNNClassifier) -> None:
    model.set_backbone_trainable(False)
    model.set_context_trainable(False)
    for param in model.readout.linear.parameters():
        param.requires_grad_(False)


def run_task3_episodes(model, dataset, device, args, cfg):
    model.eval()
    results = []
    for episode in range(args.num_episodes):
        support_x, support_y, query_x, query_y = sample_episode(
            dataset, args.support_size, args.query_size
        )
        support_x = support_x.to(device)
        support_y = support_y.to(device)
        query_x = query_x.to(device)
        query_y = query_y.to(device)
        model.reset_fast_weights(task_id=2)
        z_query = model.get_prompt(task_id=2, batch_size=query_x.size(0), device=device)
        with torch.no_grad():
            logits_before, _, _ = model(query_x, z_query, task_id=2, noise_std=args.noise_std)
            acc_before = accuracy_from_logits(logits_before, query_y)
            if cfg.get("use_fast", False):
                support_prompt = model.get_prompt(task_id=2, batch_size=support_x.size(0), device=device)
                model(support_x, support_prompt, task_id=2, noise_std=args.noise_std)
                model.fast_hebbian_update(support_y, task_id=2)
                logits_after, _, _ = model(query_x, z_query, task_id=2, noise_std=args.noise_std)
                acc_after = accuracy_from_logits(logits_after, query_y)
            else:
                logits_after, _, _ = model(query_x, z_query, task_id=2, noise_std=args.noise_std)
                acc_after = accuracy_from_logits(logits_after, query_y)
        results.append((acc_before, acc_after))
        print(
            f"Episode {episode+1}/{args.num_episodes}: acc_before={acc_before*100:.2f}% acc_after={acc_after*100:.2f}%"
        )
    before = sum(r[0] for r in results) / len(results)
    after = sum(r[1] for r in results) / len(results)
    print(f"Task3 summary: mean acc_before={before*100:.2f}%, acc_after={after*100:.2f}%")


def evaluate_old_tasks(model, task1_loader, task2_loader, device):
    model.eval()
    model.reset_fast_weights(task_id=2)
    task1_metrics = evaluate(model, task1_loader, device, task_id=0, use_self_prompt=False)
    task2_metrics = evaluate(model, task2_loader, device, task_id=1, use_self_prompt=False)
    print_metric("Task1 eval", task1_metrics)
    print_metric("Task2 eval", task2_metrics)


def task3_generalization(model, dataset, device, args):
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.query_size, shuffle=False)
    model.eval()
    accs = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            model.reset_fast_weights(task_id=2)
            prompt = model.get_prompt(task_id=2, batch_size=x.size(0), device=device)
            logits, _, _ = model(x, prompt, task_id=2, noise_std=args.noise_std)
            accs.append(accuracy_from_logits(logits, y))
    if accs:
        print(f"Task3 zero-shot accuracy (no adaptation): {sum(accs)/len(accs)*100:.2f}%")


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


def accuracy_from_logits(logits, targets):
    preds = logits.argmax(dim=-1)
    return (preds == targets).float().mean().item()


def print_metric(prefix, metrics):
    loss, acc, ctx_acc = metrics
    print(f"{prefix}: loss={loss:.4f}, acc={acc*100:.2f}%, ctx_acc={ctx_acc*100:.2f}%")


def extend_state_dict_for_task3(state_dict, model):
    task_embed_key = "task_embedding.weight"
    if task_embed_key in state_dict:
        desired = model.task_embedding.weight.shape[0]
        old = state_dict[task_embed_key]
        if old.shape[0] < desired:
            padding = torch.zeros((desired - old.shape[0],) + old.shape[1:], device=old.device)
            state_dict[task_embed_key] = torch.cat([old, padding], dim=0)
        elif old.shape[0] > desired:
            state_dict[task_embed_key] = old[:desired]

    context_w_key = "context_head.weight"
    context_b_key = "context_head.bias"
    if context_w_key in state_dict:
        desired = model.context_head.weight.shape[0]
        old = state_dict[context_w_key]
        if old.shape[0] < desired:
            pad = torch.zeros((desired - old.shape[0],) + old.shape[1:], device=old.device)
            state_dict[context_w_key] = torch.cat([old, pad], dim=0)
        elif old.shape[0] > desired:
            state_dict[context_w_key] = old[:desired]
    if context_b_key in state_dict:
        desired = model.context_head.bias.shape[0]
        old = state_dict[context_b_key]
        if old.shape[0] < desired:
            pad = torch.zeros(desired - old.shape[0], device=old.device)
            state_dict[context_b_key] = torch.cat([old, pad], dim=0)
        elif old.shape[0] > desired:
            state_dict[context_b_key] = old[:desired]

    fast_w_key = "readout.fast_weights"
    if fast_w_key in state_dict:
        desired = model.readout.fast_weights.shape[0]
        old = state_dict[fast_w_key]
        if old.shape[0] < desired:
            pad_shape = (desired - old.shape[0],) + old.shape[1:]
            pad = torch.zeros(pad_shape, device=old.device)
            state_dict[fast_w_key] = torch.cat([old, pad], dim=0)
        elif old.shape[0] > desired:
            state_dict[fast_w_key] = old[:desired]


if __name__ == "__main__":
    main()

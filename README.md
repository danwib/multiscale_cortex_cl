# CL_Brain – Brain-Inspired Continual Learning Stages

This repository tracks the staged development of a cortex/hippocampus-inspired continual learning system. Each stage isolates a capability: baseline CL (Stage 0), context prompts (Stages 1–2), scratchpad fast weights (Stage 3), and behaviour/sleep scheduling (Stage 4). Future stages will introduce hippocampal replay, but the current codebase focuses on the cortical module `C`.

## Repository Structure

- `cl_brain/models/snn.py`: C_slow backbone (LIF SNN + readout) with prompt conditioning, frozen context stack, and optional fast Hebbian readout for Task 2.
- `cl_brain/data_utils.py`: SplitMNIST loaders, parity Task‑3 dataset, simple replay buffers.
- `cl_brain/training.py`: Stage‑2/3 training utilities (context pretraining, CL losses with gates, evaluation helpers).
- `cl_brain/utils.py`: gradient gating, importance estimation, metric helpers.
- `docs/stage4b_report.md`: narrative of the Stage 4 behaviour/sleep improvements.
- Entry scripts:
  - `run_stage2.py`: Stage‑2 pipeline (context pretrain + CL) with optional fast-readout diagnostics.
  - `stage3_fast_weights_experiment.py`: baseline vs. fast scratchpad sweep on Task 2 (SplitMNIST digits), logging fast probe and diagnostics.
  - `stage3_task3_scratchpad_experiment.py`: Stage‑3b Task 3 episodes (parity MNIST) showing scratchpad adaptation while C_slow is frozen.
  - `stage4_behavior_sleep_experiment.py`: Stage‑4b behaviour/sleep schedule with multi-task replay and fast weights disabled during sleep.
- `stage3_task3_scratchpad_experiment.py`: Stage-3b experiment that freezes the slow cortex and evaluates scratchpad-only Task-3 adaptation on MNIST parity episodes.

## Stages & Experiments

### Stage 0 – SplitMNIST baseline
- Train Tasks 0 & 1 sequentially with rehearsal buffers and distillation.
- Entry point: `run_stage2.py` with `--context-pretrain-epochs 0 --use-fast-weights False`.

### Stage 1–2 – Context prompts
- Offline “sleep” phase trains context GRU/head against fixed task embeddings, then freezes the stack.
- Online CL uses teacher prompts only (no fast weights) with distillation + gating.
- Entry point: `run_stage2.py` (context pretrain + CL run).

### Stage 3 – Scratchpad for Task 2
- Task 2 is parity MNIST: zero-shot ≈ 0.16; scratchpad episodes jump to ≈ 0.5 after Hebbian updates.
- Slow cortex stays frozen.
- Experiments:
  - `stage3_fast_weights_experiment.py` – baseline vs scratchpad on SplitMNIST Task 2.
  - `stage3_task3_scratchpad_experiment.py` – Task 3 parity episodes with C_slow frozen.

### Stage 4 – Behaviour vs Sleep (C-only)
- Behaviour phase: C_slow frozen, Task 2 handled via scratchpad, replay buffers populated for all tasks.
- Sleep phase: C_slow updates from buffers (Tasks 0/1/2) with fast weights disabled, multi-task loss weights configurable.
- Zero-shot eval after each cycle to track consolidation.
- Entry point: `stage4_behavior_sleep_experiment.py` (details in `docs/stage4b_report.md`).

## Example Commands

```bash
# Stage 2: context pretrain + CL (Tasks 0/1)
python run_stage2.py \
  --init-checkpoint artifacts/stage1_model.pt \
  --context-pretrain-epochs 5 \
  --save-context-checkpoint artifacts/stage2_context_pretrained.pt \
  --save-full-checkpoint artifacts/stage2_full.pt \
  --epochs-task1 5 --epochs-task2 5 \
  --lambda-ctx 0.5 --lambda-z 1.0 \
  --use-fast-weights --fast-lr 0.05 --fast-decay 0.2

# Stage 3 sweep: baseline vs scratchpad on SplitMNIST Task 2
python stage3_fast_weights_experiment.py \
  --init-checkpoint artifacts/stage1_model.pt \
  --context-pretrain-epochs 5 \
  --epochs-task1 5 --epochs-task2 5 \
  --lambda-ctx 0.5 --lambda-z 1.0 \
  --run-baseline \
  --fast-lr-grid 0.01,0.02 \
  --fast-decay-grid 0.2,0.5

# Stage 3b Task-3 scratchpad episode (parity MNIST)
python stage3_task3_scratchpad_experiment.py \
  --stage2-checkpoint artifacts/stage2_full.pt \
  --support-size 32 --query-size 128 --num-episodes 50 \
  --fast-lr 0.01 --fast-decay 0.1 --fast-alpha 0.5 --run-baseline

# Stage 4b behaviour/sleep cycles (buffers instead of hippocampus)
python stage4_behavior_sleep_experiment.py \
  --stage2-checkpoint artifacts/stage2_full.pt \
  --num-cycles 5 --behaviour-steps 50 --sleep-steps 100 \
  --task3-support 32 --task3-query 128 \
  --sleep-task-weights 1.0,1.0,1.0 \
  --fast-lr 0.01 --fast-decay 0.1 --fast-alpha 0.5 \
  --metrics-file stage4_metrics.json
```

All scripts print per-phase summaries (behaviour, sleep, evaluation) and write JSON metrics for plotting. Adjust hyperparameters with `--help`. Prompts can be “teacher-only” by setting `--lambda-z 0` and `--teacher-forcing-start/end 1`. For fast-weight experiments, tune `--fast-lr/decay/alpha` and compare against the baseline (`--run-baseline`).

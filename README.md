# CL_Brain Stage-1 Prompted Baseline

This repository tracks the staged build-out of a cortex/hippocampus-inspired continual learning system. Stage 0 introduced a clean SNN + rehearsal baseline. Stage 1 (current) augments that backbone with fast prompt/context state and a task-prediction head so the "cortex" can switch behaviour instantly without weight changes.

## Structure

- `cl_brain/models/snn.py`: reusable prompt-conditioned SNN backbone with LIF layers, surrogate gradients, prompt embeddings, and a context head.
- `cl_brain/data_utils.py`: SplitMNIST loaders and rehearsal buffer helpers.
- `cl_brain/training.py`: Task-1 trainer, Task-2 continual trainer with teacher + buffer, prompt-aware evaluation utilities, and gradient gating.
- `cl_brain/utils.py`: neuron importance and gradient-gating helpers (global + per-neuron).
- `run_stage1.py`: runnable script configuring and executing the Stage-1 pipeline end-to-end, including prompt/context training probes.

## Usage

```bash
python run_stage1.py --data-dir ./data --epochs-task1 5 --epochs-task2 5 --lambda-ctx 0.5
```

Artifacts (model checkpoint + JSON metrics) are stored in `./artifacts` by default. Use `--help` on the script for the full list of tunable hyperparameters, including prompt dimension, context loss weight, gating strengths, and buffer sizes.

The script prints:

1. Task-specific accuracy and context-head accuracy after each phase.
2. A small "context probe" confirming the same image produces different logits when paired with different task prompts.

To emulate the original Stage-0 behaviour, set `--lambda-ctx 0` (disabling the context loss) while still feeding task prompts of your choice. Subsequent stages will build on this prompt-conditioned scaffold by adding scratchpad memories and hippocampal replay.

This layout is designed to be extended in later stages with prompt vectors, scratchpads, and hippocampal replay modules while keeping the current code path lightweight and testable.

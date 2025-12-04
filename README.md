# CL_Brain Stage-2 Self-Prompted Baseline

This repository tracks the staged build-out of a cortex/hippocampus-inspired continual learning system. Stage 0 introduced a clean SNN + rehearsal baseline. Stage 1 added externally supplied prompts and a context head. Stage 2 (current) equips the cortex with a context RNN that infers prompts on the fly, gradually phasing out explicit task IDs.

## Structure

- `cl_brain/models/snn.py`: reusable prompt-conditioned SNN backbone with LIF layers, surrogate gradients, prompt embeddings, a context head, and a GRU-based context RNN that emits inferred prompts.
- `cl_brain/data_utils.py`: SplitMNIST loaders and rehearsal buffer helpers.
- `cl_brain/training.py`: Trainers/evaluators that support prompt matching losses, scheduled teacher forcing, buffer rehearsal, and gradient gating.
- `cl_brain/utils.py`: neuron importance and gradient-gating helpers (global + per-neuron).
- `run_stage2.py`: runnable script configuring and executing the Stage-2 pipeline end-to-end, including teacher-forcing schedules, self-prompted evaluation, and context probes.

## Usage

```bash
python run_stage2.py --data-dir ./data --epochs-task1 5 --epochs-task2 5 --lambda-ctx 0.5 --lambda-z 1.0
```

Artifacts (model checkpoint + JSON metrics) are stored in `./artifacts` by default. Use `--help` on the script for the full list of tunable hyperparameters, including prompt dimension, context loss/match weights, gating strengths, teacher-forcing schedule, and buffer sizes.

The script prints:

1. Task-specific accuracy and context-head accuracy after each phase for both teacher-supplied and self-inferred prompts.
2. A "context probe" that primes the context RNN with Task-1 vs Task-2 streams and shows the same image leading to different logits purely from inferred prompts.

To emulate Stage-1 behaviour, run with `--lambda-z 0` and keep `--teacher-forcing-start 1 --teacher-forcing-end 1` so prompts remain teacher-specified. Subsequent stages will attach scratchpad memories and hippocampal replay while continuing to rely on this modular scaffold.

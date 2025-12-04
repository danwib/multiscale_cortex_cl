# CL_Brain Stage-2 Self-Prompted Baseline

This repository tracks the staged build-out of a cortex/hippocampus-inspired continual learning system. Stage 0 introduced a clean SNN + rehearsal baseline. Stage 1 added externally supplied prompts and a context head. Stage 2 (current) equips the cortex with a context RNN that infers prompts on the fly, gradually phasing out explicit task IDs.

## Structure

- `cl_brain/models/snn.py`: reusable prompt-conditioned SNN backbone with LIF layers, surrogate gradients, prompt embeddings, a context head, and a GRU-based context RNN that emits inferred prompts.
- `cl_brain/data_utils.py`: SplitMNIST loaders and rehearsal buffer helpers.
- `cl_brain/training.py`: Trainers/evaluators that support prompt matching losses, scheduled teacher forcing, buffer rehearsal, and gradient gating.
- `cl_brain/utils.py`: neuron importance and gradient-gating helpers (global + per-neuron).
- `run_stage2.py`: handles both context pretraining (offline slow phase) and continual learning (teacher-forced online phase), then reports teacher/self metrics plus context diagnostics.

## Usage

```bash
python run_stage2.py \
  --init-checkpoint artifacts/stage1_model.pt \
  --context-pretrain-epochs 5 \
  --save-context-checkpoint artifacts/stage2_context_pretrained.pt \
  --epochs-task1 5 --epochs-task2 5 \
  --lambda-ctx 0.5 --lambda-z 1.0
```

The script now runs two phases in one go:

1. **Offline context pretraining (slow phase)** – freezes the spiking backbone, trains the GRU/head against fixed task embeddings using both tasks, and optionally saves the stabilized context checkpoint. This mirrors a sleep-like consolidation step so z-mappings don’t drift during CL.
2. **Continual learning with teacher-forced prompts (online phase)** – reloads the frozen context stack, trains only the backbone with the usual distillation + gating losses, and prints diagnostics comparing teacher vs self prompts.

Artifacts (model checkpoint + JSON metrics) are stored in `./artifacts` by default. Use `--help` on the script for the full list of tunable hyperparameters, including prompt dimension, context loss/match weights, gating strengths, teacher-forcing schedule, and buffer sizes.

The script prints:

1. Task-specific accuracy and context-head accuracy after each phase for both teacher-supplied and self-inferred prompts.
2. A "context probe" that primes the context RNN with Task-1 vs Task-2 streams and shows the same image leading to different logits purely from inferred prompts.

To emulate Stage-1 behaviour, run with `--lambda-z 0` and keep `--teacher-forcing-start 1 --teacher-forcing-end 1` so prompts remain teacher-specified. Subsequent stages will attach scratchpad memories and hippocampal replay while continuing to rely on this modular scaffold.

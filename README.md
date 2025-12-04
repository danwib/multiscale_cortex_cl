# CL_Brain Stage-2 Self-Prompted Baseline

This repository tracks the staged build-out of a cortex/hippocampus-inspired continual learning system. Stage 0 introduced a clean SNN + rehearsal baseline. Stage 1 added externally supplied prompts and a context head. Stage 2 (current) equips the cortex with a context RNN that infers prompts on the fly, gradually phasing out explicit task IDs.

## Structure

- `cl_brain/models/snn.py`: reusable prompt-conditioned SNN backbone with LIF layers, surrogate gradients, prompt embeddings, a context head, and a GRU-based context RNN that emits inferred prompts.
- `cl_brain/data_utils.py`: SplitMNIST loaders and rehearsal buffer helpers.
- `cl_brain/training.py`: Trainers/evaluators that support prompt matching losses, scheduled teacher forcing, buffer rehearsal, gradient gating, and Hebbian fast-weight updates.
- `cl_brain/utils.py`: neuron importance and gradient-gating helpers (global + per-neuron).
- `run_stage2.py`: handles both context pretraining (offline slow phase) and continual learning (teacher-forced online phase), optional fast scratchpad (Hebbian readout) plus teacher/self prompt diagnostics.
- `stage3_fast_weights_experiment.py`: convenience script that runs baseline vs. fast-scratchpad experiments, prints the standard diagnostics, and performs fast-weight adaptation probes.
- `stage3_task3_scratchpad_experiment.py`: Stage-3b experiment that freezes the slow cortex and evaluates scratchpad-only Task-3 adaptation on MNIST parity episodes.
- `stage4_behavior_sleep_experiment.py`: Stage-4 behaviour/sleep schedule using replay buffers (C-only), alternating between behaviour (scratchpad for Task 3, no slow updates) and sleep (multi-task replay with fast weights disabled) while tracking zero-shot accuracy (see `docs/stage4b_report.md`).
- `stage3_task3_scratchpad_experiment.py`: Stage-3b experiment that freezes the slow cortex and evaluates scratchpad-only Task-3 adaptation on MNIST parity episodes.

## Usage

```bash
python run_stage2.py \
  --init-checkpoint artifacts/stage1_model.pt \
  --context-pretrain-epochs 5 \
  --save-context-checkpoint artifacts/stage2_context_pretrained.pt \
  --epochs-task1 5 --epochs-task2 5 \
  --lambda-ctx 0.5 --lambda-z 1.0 \
  --use-fast-weights --fast-lr 0.05 --fast-decay 0.2

# Optional: baseline vs. fast scratchpad comparison with extra probes
python stage3_fast_weights_experiment.py \
  --init-checkpoint artifacts/stage1_model.pt \
  --context-pretrain-epochs 5 \
  --epochs-task1 5 --epochs-task2 5 \
  --lambda-ctx 0.5 --lambda-z 1.0 \
  --run-baseline \
  --fast-lr-grid 0.01,0.02 \
  --fast-decay-grid 0.2,0.5

# Stage-3b Task-3 scratchpad episodes (slow cortex frozen)
python stage3_task3_scratchpad_experiment.py \
  --stage2-checkpoint artifacts/stage2_context_pretrained.pt \
  --support-size 32 --query-size 128 --num-episodes 50 \
  --fast-lr 0.01 --fast-decay 0.1 --fast-alpha 0.5 --run-baseline

# Stage-4 behaviour/sleep cycles (buffers instead of hippocampus)
python stage4_behavior_sleep_experiment.py \
  --stage2-checkpoint artifacts/stage2_full.pt \
  --num-cycles 5 --behaviour-steps 50 --sleep-steps 100 \
  --task3-support 32 --task3-query 128 \
  --sleep-task-weights 1.0,1.0,1.0 \
  --fast-lr 0.01 --fast-decay 0.1 --fast-alpha 0.5 \
  --metrics-file stage4_metrics.json
```

The script now runs two phases in one go:

1. **Offline context pretraining (slow phase)** – freezes the spiking backbone, trains the GRU/head against fixed task embeddings using both tasks, and optionally saves the stabilized context checkpoint. This mirrors a sleep-like consolidation step so z-mappings don’t drift during CL.
2. **Continual learning with teacher-forced prompts (online phase)** – reloads the frozen context stack, trains only the backbone with the usual distillation + gating losses, optionally enables the Hebbian scratchpad on the readout, and prints diagnostics comparing teacher vs self prompts.

Artifacts (model checkpoint + JSON metrics) are stored in `./artifacts` by default. Use `--help` on the script for the full list of tunable hyperparameters, including prompt dimension, context loss/match weights, gating strengths, teacher-forcing schedule, and buffer sizes.

The script prints:

1. Task-specific accuracy and context-head accuracy after each phase for both teacher-supplied and self-inferred prompts.
2. A "context probe" that primes the context RNN with Task-1 vs Task-2 streams and shows the same image leading to different logits purely from inferred prompts.

To emulate Stage-1 behaviour, run with `--lambda-z 0` and keep `--teacher-forcing-start 1 --teacher-forcing-end 1` so prompts remain teacher-specified. Subsequent stages will attach scratchpad memories and hippocampal replay while continuing to rely on this modular scaffold.

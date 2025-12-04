# CL_Brain Stage-0 Baseline

This repository implements the Stage-0 baseline for a cortex/hippocampus-inspired continual learning system. The focus is on a modular spiking neural network trained on SplitMNIST with rehearsal and gating mechanisms to stabilize previous knowledge.

## Structure

- `cl_brain/models/snn.py`: reusable SNN backbone with LIF layers and surrogate gradients.
- `cl_brain/data_utils.py`: SplitMNIST loaders and rehearsal buffer helpers.
- `cl_brain/training.py`: Task-1 trainer, Task-2 continual trainer with teacher + buffer, and evaluation utilities.
- `cl_brain/utils.py`: neuron importance and gradient-gating helpers (global + per-neuron).
- `run_stage0.py`: runnable script configuring and executing Stage-0a/b/c pipeline end-to-end.

## Usage

```bash
python run_stage0.py --data-dir ./data --epochs-task1 5 --epochs-task2 5
```

Artifacts (model checkpoint + JSON metrics) are stored in `./artifacts` by default. Use `--help` on the script for the full list of tunable hyperparameters, including gating strengths and buffer sizes.

This layout is designed to be extended in later stages with prompt vectors, scratchpads, and hippocampal replay modules while keeping the current code path lightweight and testable.

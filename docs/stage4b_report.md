# Stage 4b Behaviour/Sleep Upgrade Report

## Goals

- Preserve Task 0/1 accuracy during sleep.
- Consolidate Task 2 knowledge into `C_slow` while keeping behaviour scratchpad-only.
- Disable fast weights whenever gradients/zero-shot evaluation occur.
- Provide clear behaviour/sleep/evaluation metrics each cycle.

## Key Changes

### Slow-only forward path
- `SNNClassifier.forward(... use_fast_weights=False)` bypasses fast logits.
- Added `forward_slow_only` helper for future reuse.
- Zero-shot evaluation and sleep replay always call the slow-only path, ensuring scratchpad weights never influence gradients.

### Replay buffers and sampling
- `ReplayBuffer.sample` now returns `None` when empty to avoid crashes early in training.
- Behaviour now logs Task 0/1 accuracy and pushes a random sample from each batch into their buffers.
- Task 2 support samples (post scratchpad update) continue to populate the Task-2 buffer.

### Sleep phase replay
- `run_sleep` samples mini-batches from **all three** buffers each step, combines their CE losses with user-set weights (`--sleep-task-weights`), and applies Stage-2 gradient gates (`apply_gradient_gates`).
- Fast weights are disabled throughout sleep; gradients update only `C_slow`.
- Every `log_interval` steps the script evaluates Task-2 zero-shot accuracy on held-out data (`sleep_eval_acc`).

### Evaluation changes
- `evaluate()` accepts `use_fast_weights=False`; Stage-4 zero-shot eval runs Tasks 0/1/2 without the scratchpad.
- Evaluation logs now use numeric task IDs, matching behaviour/sleep logs.

### Logging & CLI
- Behaviour, Sleep, and Evaluation phases print human-readable summaries each cycle.
- JSON metrics remain in `stage4_metrics.json`.
- README documents the Stage-4 command plus the new `--sleep-task-weights` flag.

## Outcome

- Behaviour: Task 0/1 accuracies stay near the Stage-2 baseline (~98%/~99.5%) while Task 2 scratchpad jumps from ~0.16 to ~0.5 within an episode.
- Sleep: replay updates `C_slow` on Tasks 0/1/2 simultaneously, preventing catastrophic forgetting and steadily raising Task-2 zero-shot accuracy.
- Evaluation: after each cycle, all three tasks are reported with fast weights off, making trends easy to interpret.

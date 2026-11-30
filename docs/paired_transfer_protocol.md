# Protocol for comparing movement representations across tasks

Use generated controls with a known movement trajectory, a disturbance to the time origin, a task-specific latent ability and a competing termination event. Evaluate them before fitting real records.

- Audit the time origin, fixed physical references, native-grid event intervals and repeated trials. Keep simulated coordinate perturbation distinct from device calibration.
- Freeze the endpoint and observation deadline from task definition and coverage before allocating labels to models. Preserve unknown values when a record ends before the event can be classified.
- Compare the traditional baseline, baseline with straight movement, baseline with specialty movement and the model with both. Fit scaling inside training folds and hold out each athlete's observations together. Use identical comparison cohorts and paired losses. Use Brier score for binary outcomes.
- Check whether the gain differs by task using the same athletes. Include shared settings in uncertainty calculations and separately refit while holding out those settings. Use fixed-prediction bounds to show what unknown labels can change.

The accompanying generated controls and evaluation code are data-independent. The authorized recovery entry is in [RECOVERY.md](../RECOVERY.md).

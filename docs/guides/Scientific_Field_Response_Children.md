# Raw scientific children of field-response runs

`tools/scientific_child.py` creates an independent writable run from a stopped raw field-response checkpoint. It keeps the native recipe, named AdamW groups and moments, normalization, sampling/RNG/provider state, learning-rate schedule, parent scalar histories, best-field selector and inherited parameter average. The child owns a separate saved configuration, ordered recording definitions and history interval. The source remains protected by its existing training lock.

Use an empty DATA2 output beneath the declared storage budget. Initialization performs no fitting. For a faithful continuation, omit `--supported-response`; the child must retain the exact original recording definitions. A new objective is an explicit scientific child using `--supported-response ATTACHMENT.json`; original loss definitions and accumulation order remain a prefix, and added columns are blank in the inherited rows.

```bash
python tools/scientific_child.py \
  --source PARENT/checkpoints/epoch_2000_model.pt \
  --output ROUND/training/CASE/Descriptive_Baseline_Continuation \
  --storage-root ROUND \
  --total-epochs 3000

python tools/relation_anchored_train.py fit \
  --recipe ROUND/training/CASE/Descriptive_Baseline_Continuation/configs/resolved_config.json \
  --output ROUND/training/CASE/Descriptive_Baseline_Continuation \
  --resume latest --stop-after 2100 --device "$DEVICE"
```

The execution horizon remains 3000 when a segment stops at 2100 or 2500. Resume through the same public CLI with a later stop. The original Thermal schedule stays clamped at its terminal learning rate after age 2000; Wind retains its original constant learning rate. The epoch-10 checkpoint declaration, existing monitoring cadence and future 100-epoch checkpoints are retained. Curves refresh every ten epochs and at reviews/stops, using saved histories without additional model evaluation.

The inherited best-field alias keeps the historical selected raw weights, average, score and age. Its child identity makes it usable through the ordinary child inference CLI, while `metrics/field_response_branch.json` retains the exact historical checkpoint path and selector provenance. Future selection replaces it only when the original policy finds a better child epoch.

## Recovery qualification and numerical claims

`tools/verify_scientific_child_recovery.py` runs two new epochs uninterrupted and a matched two-epoch path with a normal process exit after the first epoch. The second process reloads the saved configuration with its JSON keys reordered, restores and appends. It verifies raw state, named optimizer moments/clocks, parameter averages, provider state, ordered recordings, subsequent native/auxiliary draws and protected parent records. Each invocation consumes four technical training epochs, including unsuccessful trials.

```bash
python tools/verify_scientific_child_recovery.py \
  --source PARENT/checkpoints/epoch_2000_model.pt \
  --output-root ROUND/qualification/CASE/Descriptive_Recovery \
  --storage-root ROUND --total-epochs 3000 --device "$DEVICE" \
  --deterministic-backend
```

The optional deterministic backend applies only to these disposable qualification workers. Every CUDA worker sets deterministic algorithms before CUDA use and receives `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Ordinary public fits retain their original kernels. This distinction separates reproducible recovery from independent FP32 trajectory differences; it does not establish that a deterministic qualification trajectory equals an ordinary training trajectory. The verifier retains both first-new-epoch checkpoints, records first-epoch and final tensor differences, and uses the existing numerical tolerances without widening them. Failed receipts remain evidence rather than a passed qualification claim.

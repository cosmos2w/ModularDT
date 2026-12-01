# Active field-response children

This operation starts a separately recorded child of a stopped Thermal run that already trains with paired field-response supervision. Each auxiliary pair predicts the two saved scenes at common valid physical positions. The absolute term compares each prediction with its own saved field; the difference term compares the predicted change with the difference between those saved fields. These scene pairs do not, by themselves, establish a fixed-control edit or a derivative.

The child retains the model, all trainable parameters, named AdamW groups and moments, optimizer clocks, native sample order, auxiliary pair schedule, RNG, normalization, calibration and original learning-rate schedule. Set the separate difference-contribution multiplier to `1` to retain the calibrated difference term or `0` to remove its gradient contribution while retaining both auxiliary scene predictions and absolute anchors. The raw difference remains a separate recorded diagnostic. The weighted difference component remains one of the same eleven objective components; its value is zero for the withdrawal child. A change in query tile is optional, affects execution rather than the mathematical input, and needs a matched workload qualification before adoption.

## Supported source and saved records

The supported parent is a stopped, internally consistent `csv_v3` Thermal `field_response` run with active field-response pairs, a completed checkpoint and the full saved run. Its resolved recipe, checkpoint, current latest state, committed training and validation records, selected-field checkpoint, provider calibration and required source resources must agree. The saved launch recipe may have an older execution horizon than the completed checkpoint; authorized saved horizon records and the stopped checkpoint establish the boundary. No filename or historical run name is used as an eligibility rule. Native-only reader-schedule children remain a separate operation and still reject active response attachments. This Thermal operation is not a claim of qualified recovery for arbitrary case adapters.

The child's field selector starts with the source boundary checkpoint and its actual boundary validation score. Earlier source selections remain provenance. All source values and original column order are retained in the child's appendable history; new available execution diagnostics have blank cells for inherited epochs. A byte-exact independent copy of the original source history and each available historical definition interval are kept in `metrics/`. The saved native-only prefix, if present, is labeled separately from subsequent response training. The child interval begins at the next epoch, and ordinary resume appends under its own saved ordered columns and objective definitions. Its TRAIN total represents the objective actually used in that interval; compare physical response separately rather than treating totals from different multipliers as one common performance score.

## Initialize and resume

Use an available compatible runtime device and a budgeted storage root. This example starts a child from a saved age of 3000, with an independently declared final age of 3500. Initialization itself performs no fitting.

```bash
PARENT_RUN=/path/to/stopped_response_run
CHILD_RUN=/path/to/Mature_State_Consolidation
STORAGE_ROOT=/path/to/budgeted_output_storage
DEVICE=cuda:0

python tools/field_response_child.py \
  --source "$PARENT_RUN/checkpoints/latest_model.pt" \
  --output "$CHILD_RUN" \
  --storage-root "$STORAGE_ROOT" \
  --difference-multiplier 0 \
  --total-epochs 3500 \
  --no-formal-alias

python tools/relation_anchored_train.py fit \
  --recipe "$CHILD_RUN/configs/resolved_config.json" \
  --output "$CHILD_RUN" \
  --resume latest \
  --stop-after 3100 \
  --device "$DEVICE"
```

Choose `--difference-multiplier 1` to retain the difference contribution. `--query-tile-size` may select a separately qualified query tile; omit it to retain the parent's setting. The optional `--formal-alias` is reserved for an eligible full TRAIN600 child whose output is a direct child of the configured storage root, such as `STORAGE_ROOT/Run_Name`. The declared horizon does not stretch or restart the saved optimizer schedule. If the original schedule has finished, its saved final learning rate is retained.

## Fresh-process recovery qualification

The verifier creates two disposable children of the same source and multiplier. One runs two new epochs uninterrupted. The other exits normally after one completed epoch and resumes in a fresh process using the saved configuration with its JSON keys reordered. It omits only an additional off-cadence terminal validation in the first segment so that both trajectories use the same validation schedule; scheduled reviews and clean-stop reviews remain enabled. Each invocation consumes four new training epochs. Run it separately for each multiplier and include this work in the technical budget.

```bash
RECOVERY_ROOT=/path/to/new_Response_Recovery_Check

python tools/verify_field_response_recovery.py \
  --source "$PARENT_RUN/checkpoints/latest_model.pt" \
  --output-root "$RECOVERY_ROOT" \
  --storage-root "$STORAGE_ROOT" \
  --difference-multiplier 0 \
  --total-epochs 3500 \
  --device "$DEVICE"
```

The receipt records exact initial state, fresh-process model and named-optimizer restoration, RNG and provider state, saved definitions, selector and unchanged source records. At the restart boundary, it checks the restored next observations against an independent reconstruction from that interrupted checkpoint; it does not compare them with an uninterrupted checkpoint at that boundary. After both trajectories complete, it compares their next native and response observations exactly. Subsequent floating-point tensors, loss records and selector values are reported with the predeclared tolerances used for the historical Thermal workload; numerical misses remain in the receipt and are not described as bitwise agreement. It also records any trajectory-dependent routing work-count differences. The verifier checks structural observation and execution counts separately and does not turn their discrepancies into numerical tolerance allowances. Use the same separately qualified tile for the two scientific children.

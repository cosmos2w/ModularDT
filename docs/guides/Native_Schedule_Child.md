# Native reader schedule children

This operation starts a new run from a completed native-field training run and changes how its existing full and restricted readers are used. `sampled_equal_probability` chooses one reader with equal probability for each effective training batch; `dual` averages both readers for each batch. Validation averages both readers. The operation retains the model, native targets, physical positions and measures, case membership and order, normalization, sampling, optimizer state and original learning-rate schedule. It does not create physical data or authorize further training by itself.

## Supported source

The source must be a completed, terminal `csv_v3` run with checkpoint schema version 2 and the `observation_response` training profile in `coupled_native` / `native_control` mode. Its reader policy is `sampled_equal_probability` or `dual`, with equal reader probability and response updates disabled. An optional finite-observation attachment must be genuinely disabled; its saved shared definitions and calibration remain accessible and are retained. Active response or finite-observation attachments are outside this operation. This describes the supported native profile, not a claim that arbitrary historical checkpoints or case adapters have been qualified.

Supply a checkpoint from its complete saved run, not a checkpoint alone. The run must retain its artifact-layout marker, resolved configuration, experiment identity, recording definitions, committed training and validation CSVs, field-selected checkpoint, and any inherited reader-branch receipts and definitions. The checkpoint must contain completed-epoch model, optimizer, sampler, random-number and provider state; its saved epoch must equal the source execution horizon. The committed records need an aggregate field-selection value at that boundary and must agree with the source's saved selection. Required dataset resources and any disabled attachment's shared definition must remain accessible. A relocated run needs these same records and references; its directory name and location are not scientific eligibility rules.

## Initialize and resume

For example, given a supported parent completed at epoch 2000, the following creates a separately named paired-reader child with a declared execution horizon of 2002. Set the paths to existing source and budgeted storage locations, choose a new empty child location, and select an available runtime device for `DEVICE`.

```bash
PARENT_RUN=/path/to/completed_native_run
CHILD_RUN=/path/to/Paired_Native_Continuation
STORAGE_ROOT=/path/to/budgeted_output_storage
DEVICE=cuda:0

python tools/native_schedule_child.py \
  --source "$PARENT_RUN/checkpoints/latest_model.pt" \
  --output "$CHILD_RUN" \
  --storage-root "$STORAGE_ROOT" \
  --reader-policy dual \
  --total-epochs 2002 \
  --no-formal-alias

python tools/relation_anchored_train.py fit \
  --recipe "$CHILD_RUN/configs/resolved_config.json" \
  --output "$CHILD_RUN" \
  --resume latest \
  --stop-after 2002 \
  --device "$DEVICE"
```

Use `sampled_equal_probability` to select the sampled reader instead. The selected policy, descriptive child name and output/storage locations, declared execution horizon, and child selection scope are the permitted changes. The child name defaults to the output directory name and can be set explicitly with `--name`. The example disables a formal run alias for a disposable or development child; an eligible formal run may use the CLI's formal-alias option according to the project's storage rules. GPU choice is a runtime setting and does not alter the saved scientific configuration.

The execution horizon must be later than the source epoch. It bounds the child run; it does not reset, stretch or replace the saved optimizer schedule. When the horizon extends beyond the original schedule, the existing schedule retains its saved final learning rate. Resume uses the child checkpoint and saved definitions, including their ordered loss accumulation and recording columns.

The child begins selection at the source boundary: its initial field-selected checkpoint is the source boundary checkpoint and its initial score is the boundary validation score. Subsequent child validation can replace that selection. The source's historical best remains recorded as provenance, but it does not silently compete across the new policy boundary. Source CSV prefixes and each inherited recording-definition interval are copied independently into the child; `metrics/native_reader_branch.json` records their epoch bounds and the new policy. Source files remain unchanged.

## Fresh-process recovery check

For an authorized technical check, the public verifier initializes two disposable children from the same source. One runs two new epochs uninterrupted; the other exits after a normal checkpoint and resumes in a fresh process with the saved configuration's JSON keys reordered. Each invocation consumes four new training epochs in total and needs its own new output directory:

```bash
RECOVERY_ROOT=/path/to/new_Native_Recovery_Check

python tools/verify_native_schedule_recovery.py \
  --source "$PARENT_RUN/checkpoints/latest_model.pt" \
  --output-root "$RECOVERY_ROOT" \
  --storage-root "$STORAGE_ROOT" \
  --reader-policy dual \
  --total-epochs 2002 \
  --device "$DEVICE"
```

The verifier restores both children through the existing inference consumer, checks their inherited source state and intervals, and compares the resulting checkpoint, selector, CSV prefix, ordered loss values, validation rows and next native/reader draws. Its `recovery_receipt.json` also records the unchanged optimizer schedule and the rates actually recorded in both appended epochs. It disables formal aliases for its disposable children. Choose an execution horizon that includes the two new epochs, and budget the generated checkpoints and logs in the designated storage before invoking it.

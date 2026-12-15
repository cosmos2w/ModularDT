# Training HONF on your own data

HONF learns one predictor of the physical fields of a scene. To estimate a response, predict both scenes with the same weights, transform the outputs to physical units, align the observations and subtract the first prediction from the second. A measured change can be exactly zero. Missing observations contribute no target.

Start with the [CPU example](#run-the-cpu-example). If you have a native HONF task, go to [Declare the physical comparisons](#declare-the-physical-comparisons). For a new dataset, start with [Build a native reader](#build-a-native-reader). The [training settings](#configure-the-two-stages) and [verification checklist](#verify-the-integration) apply to both paths.

## Run the CPU example

Run commands from the checkout root with Python 3.10 or newer and a compatible PyTorch installation. The example generates six training scenes and two validation scenes in memory. It uses the same optimizer, sampler, checkpoint and history machinery as a larger case. Two epochs exercise the stage change and a real process restart. The synthetic scores have no physical interpretation.

```bash
python -m pip install -e ".[dev,visualization]"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
ENTRY=tools/example_field_response.py
RECIPE=configs/examples/analytic_field_response.json
RUN=runs/field_response_example

python "$ENTRY" inspect --recipe "$RECIPE" --device cpu
python "$ENTRY" fit --recipe "$RECIPE" --device cpu --output "$RUN" --stop-after 1
python "$ENTRY" fit --recipe "$RUN/configs/resolved_config.json" --device cpu --output "$RUN" --resume latest --stop-after 2
python "$ENTRY" evaluate --recipe "$RUN/configs/resolved_config.json" --device cpu --output "$RUN" --checkpoint latest --weights averaged
```

Use a fresh, empty output directory for a new fit. To repeat the example, copy the [recipe](configs/examples/analytic_field_response.json) and change both `storage.output_root` and `RUN` to the same unused path. Resume the original fit with the saved recipe and its original directory.

- `inspect` should report six TRAIN cases, two fields with scales from TRAIN observations, three operating pairs in three groups and six structural pairs in two groups. Inspect the `provider.factual_response` object. Its `branches` entries distinguish unique eligible pairs from scheduled draws.
- Epoch 1 fits absolute fields. Epoch 2 makes two AdamW updates and draws three operating pairs and one structural pair. Look at `work_counts.factual_operating_pairs` and `work_counts.factual_structural_pairs` in `metrics/history.csv`. These are the first two updates of the regular sampling cycle.
- `evaluate` runs the reader's native validation batches. Here it returns `field_score` and native validation losses. Signed response evaluation needs its own aligned comparison panel.

The [example entry](tools/example_field_response.py) adapts the [synthetic native task](src/honf_runtime/observation_response_fixture.py). Start with its `conditions`, `FieldModel.scene`, `FieldReader.factual_binding` and `AlignedFields.example` functions. The example deliberately uses coordinates with a matching prefix. Check real coordinates, units, masks and identities before relying on any matching row numbers.

## Build a native reader

### 1. Define the physical records

Keep the original storage format. HDF5, arrays and an in-memory generator can all produce the following logical records. The trainer consumes Python objects and tensors. It has no mandatory file layout for a new case.

| Record | Required information | Practical checks |
| --- | --- | --- |
| Scene | Stable ID, split, layout or family, domain, prescribed operating controls, coordinate frame and units | Group related realizations before splitting. Record which controls change together. |
| Members | Original physical IDs within the assembly, coordinates, prescribed attributes, sizes, measures and support radii | Keep padded slots masked. Row 7 in two unrelated layouts need not be the same physical member. |
| Environment | Coordinates, features, valid mask, cell or sample measures, sizes and stable IDs | Use geometry or other prescribed quantities available at prediction time. |
| Receivers | Query coordinates, optional local features, valid masks, IDs, anchor locations or interpolation stencils | Use the same coordinates and orientation as the scene. Test the boundary of the physical domain. |
| Observations | Field names, units, values, field-specific validity, quadrature weights and observation operator | Keep targets apart from model inputs. State which physical integral or average the weights represent. |
| Provenance | Dataset revision, split membership, fitted input/output transforms, geometry and observation conventions | Fit transforms on TRAIN only. Reload exactly the same statistics for validation, inference and resume. |

Keep TRAIN, VALID and TEST membership fixed. Derive the comparison rules from prescribed inputs. Do not filter TRAIN pairs by response magnitude or use validation or test targets to calibrate scales. A change of coordinate frame may also rotate vector components. Align both the positions and the component basis before comparing them.

### 2. Construct scene and query tensors

See [SceneBatch and QueryBatch](src/honf_forward_core/content_hypergraph/contracts.py) for validation and the [model explanation](Model_Explain.md) for how the organization is learned. Here `B` counts scenes in a batch, `M` member slots, `E` environment slots, `Q` query locations, `D` coordinate dimensions and `K` environment anchors per query. Feature widths are fixed by the model configuration.

| Object | Tensors and shapes |
| --- | --- |
| `SceneBatch` members | `module_features [B,M,Cm]`, `module_coordinates [B,M,D]`, `module_mask [B,M]`, `module_measure [B,M]`, `module_ids [B,M]`, `local_radius [B,M]` |
| `SceneBatch` environment | `environment_features [B,E,Ce]`, `environment_coordinates [B,E,D]`, `environment_mask [B,E]`, `environment_measure [B,E]`, `environment_ids [B,E]` |
| Physical scales | `coordinate_origin` and `coordinate_scale [B,D]`, `module_measure_reference` and `environment_measure_reference [B]`, geometry-aware `module_characteristic_lengths [B,M,D]` and `environment_characteristic_lengths [B,E,D]` |
| Operating input | `operating_features [B,Co]` when the operating encoder is configured |
| `QueryBatch` | `coordinates [B,Q,D]`, optional `features [B,Q,Cq]`, `query_mask [B,Q]` and `query_ids [B,Q]` |
| Anchored coverage | `anchor_indices [B,Q,K]` and `anchor_weights [B,Q,K]` into the prepared environment. Use zero weight for padding. |

Use boolean masks, integer IDs, finite coordinates, nonnegative measures and positive lengths, radii and scales. Keep padding finite. Match `scene_key` and `coordinate_frame_key` between scene and query. Save the normalizer key with the scene. Reuse the prepared organization across query tiles of the same scene. Prepare it again when the scene or weights change.

### 3. Implement the native training task

The [TaskProvider protocol](src/honf_runtime/unified_training.py) defines the boundary. Return a model and its provider from `build_native_reader(recipe, *, device, resume_payload)`. Use the resume payload for saved native preprocessing where required. The shared engine restores model and optimizer state.

| Provider methods | Contract |
| --- | --- |
| `identity_payload`, `epoch_cases` | Include a stable `dataset` and `training_case_ids` or a supported membership fingerprint. Include the model schema, units, fitted transforms and validation membership. Return the same selected TRAIN inventory once per epoch. The engine handles deterministic ordering. |
| `make_batch(case_keys, key)` | Return `TaskBatch(scene_inputs, receivers, targets, auxiliary, case_keys)`. Use `key.numpy_rng` with a stable case ID and stream name for stochastic receivers. Keep target-derived values outside scene inputs and receivers. |
| `make_scene`, `predict_native` | Prepare physical inputs, evaluate the joint predictor and return predictions and auxiliary state. Keep all supervised reads differentiable. |
| `loss_denominators`, `loss_terms` | Return denominators over the effective update and one `LossTerm(numerator, denominator, weight)` per native objective term. Supply summed differentiable numerators and the matching valid count or mass. Check unequal microbatches and the final partial update. |
| `validation_batches`, `validation_metrics`, `reduce_native_metrics`, `validation_loss_terms` | Supply a fixed validation panel, physical metrics, a reduced `field_score` or configured metric and a matching native loss breakdown. |
| `optimizer_groups`, `work_counts` | Name each group, its trainable parameters and its epoch schedule. Include every trainable parameter once. Count actual queries and other workload units. |
| `loss_metadata`, `training_history_columns`, `training_column_definitions` | Define native losses and ordered columns. For custom counters specify `dtype`, `unit` and `meaning`. Use `training_output_policy = "csv_v3"` for the worked layout below. |
| `training_state_dict`, `load_training_state_dict` | Save and restore any mutable reader or sampler state that cannot be reconstructed from the sampling key. |
| `factual_binding(sample_count=..., seed=...)` | Return the observation binding described below. Use the native provider without another auxiliary response objective. |

For a custom dataset, place the following small launcher beside `tools/relation_anchored_train.py` and make your own `pipe_network` reader importable. Use the same launcher for inspection, training, resume and evaluation. Set `"dataset": "pipe_network"` in the flat recipe. The two built-in readers already register through the [shared entry](tools/relation_anchored_train.py).

```python
from relation_anchored_train import main
from pipe_network import build_native_reader

if __name__ == "__main__":
    raise SystemExit(main(factual_readers={"pipe_network": build_native_reader}))
```

## Declare the physical comparisons

### Input conditions and pair discovery

Expose every original TRAIN scene once in `binding.deck["inputs"]`, including scenes with no eligible pair. Use its stable native ID as the key, or give the row its `native_key`. Declare all conditions that matter to physical comparability in common units and types. Use the same nonmissing keys throughout.

```python
deck = {
    "inputs": {
        "scene_01": {"source_partition": "train", "conditions": {"layout": 1, "valve": 20, "frame": "lab"}},
        "scene_02": {"source_partition": "train", "conditions": {"layout": 1, "valve": 40, "frame": "lab"}},
        "scene_03": {"source_partition": "train", "conditions": {"layout": 2, "valve": 20, "frame": "lab"}},
    },
    "changes": {"operating": ["valve"], "structural": ["layout"]},
}
```

The framework groups by all held conditions and requires every listed change to differ. Here 01–02 changes the valve and 01–03 changes the layout. The pair 02–03 changes both, so it qualifies for neither branch. A declaration such as `"structural": ["layout", "heat"]` explicitly describes a joint intervention. Omit a branch unsupported by your data.

Grouping uses exact canonical JSON values. If the task requires geometry tolerances, domain intersection tests or prescribed sampling of a very large group, the reader can provide `deck["factual_examples"]` instead of `changes`. Each record needs unique `id`, TRAIN `left` and `right` keys, `source_kind="observed"`, `action_family` set to `operating` or `structural` and a `group_id` for independent sampling. Document held and changed inputs. The [built-in bindings](src/honf_runtime/supported_response_bindings.py) illustrate specialized physical checks.

Provide `binding.identity_payload()` with the comparison declaration or a stable digest, membership, change groups, receiver definition, units, quadrature, observation version and selected views. This lets the engine reject incompatible changes on resume. Keep raw targets out of the identity.

### Field scales and support

- Set `binding.fields` to a list such as `[{"name": "head", "unit": "m"}, {"name": "solute", "unit": "mg/L"}]`. Use `"1"` for dimensionless fields. Set `binding.native_views = (0,)` for a single trained read or `(0, 1)` for an equal mean of two native reads.
- For each field, set a positive native TRAIN `scale` or `train_std`. If neither is supplied, implement `train_observations()`. Yield blocks with `source_partition="train"`, `name`, `unit`, `values` and same-shaped `masses`. Only positive-mass values contribute. The framework merges weighted centered moments in FP64 and computes the population standard deviation. A constant field needs a meaningful positive scale supplied by the reader.
- The optional dimensionless `weight` defaults to one. Zero excludes a field. Preserve the intended balance between physical families when a vector adds several components. For example, divide a family weight by three for three equally weighted velocity components. `resolution_floor` affects the resolved-change diagnostic. A measured zero change still trains the model.

### Aligned observations

Implement `binding.example(model, record, *, epoch)`. Evaluate both scenes with the same model. Return physical predictions with gradients, detached observations and the common measure. Use the record's left and right order throughout. For a dense array of `F` fields, `V` reads and `P` shared positions the return value has this structure.

```python
return {
    "source_kind": "observed",
    "fields": self.fields,
    "predictions": predictions,  # torch.Tensor [V, 2, P, F]
    "references": references,    # [2, P, F]
    "common_mask": valid,        # bool [P, F]
    "masses": masses,            # [P, F]
    "work_counts": {"neural_queries": 2 * positions, "scene_preparations": 2,
                    "common_positions": positions},
}
```

Different fields can use different receivers. For ragged data return `observations` as a list of dictionaries with `name`, `predictions [V,2,P]`, `references [2,P]`, `common_mask [P]` and `masses [P]`. The framework attaches the fitted field definition by name. A field may be absent from a particular pair.

Each physical mass must be finite, nonnegative and zero outside the common mask. For an equal-location mean, use `1 / valid_count` at valid locations. For a mesh, use the physical quadrature appropriate to the field. If sampling, account for selection probabilities and the population measure. The trainer preserves supplied masses. Select valid support before subtraction. An empty overlap contributes no loss and a supported zero difference constrains spurious changes.

## Configure the two stages

Use the [JSON fragment](configs/examples/protected_factual_response.json) or [Python helper](src/honf_runtime/protected_response.py) with a fresh native recipe. These select `training_profile="field_response"` and `factual_pair_support="auto"`. Remove other auxiliary response objectives. Keep `factual_response.reconstruction_epochs` explicit in saved recipes so the entry can distinguish this fixed schedule from older activation policies.

For a new flat recipe, keep the dataset ID, model settings, native loss, seed, batch sizes, optimizer schedule, validation and storage definitions supplied by your task. The helper sets the profile, response settings and total horizon.

```python
import json
from pathlib import Path
from honf_runtime.protected_response import field_response_schedule

recipe = json.loads(Path("native_recipe.json").read_text())
recipe.update(field_response_schedule())
Path("field_training.json").write_text(json.dumps(recipe, indent=2))
```

For example, `field_response_schedule(reconstruction_epochs=200, response_epochs=800, sample_count=64)` keeps native reconstruction for 1,000 epochs and introduces response on epoch 201. Adjust the native optimizer schedule, checkpoint list and averaging start for the intended horizon. Set `reconstruction_epochs=0` to train jointly from epoch 1. Set `enabled=False` to bypass factual supervision.

| Setting | Default for staged training | Effect |
| --- | --- | --- |
| `reconstruction_epochs` | 500 | Complete this many native epochs before drawing any response pairs. Pair eligibility and scales are prepared up front. |
| `response_epochs` in the helper | 1,500 | The recipe stores `total_epochs = reconstruction_epochs + response_epochs`. Reconstruction continues for the full horizon. |
| `seed` inside `factual_response` | 19019 | Separate deterministic streams for operating and structural draws. The native task retains its own seed. |
| `sample_count` | 128 | Receiver request passed to the observation reader. The built-in readers allow 1 through 128 per source list. |
| `cycle_length`, `extra_operating`, `structural` | 15, 4, 5 | During each 15 active optimizer updates, draw 15 operating pairs plus 4 extra operating and 5 structural pairs in distinct slots. |
| `ramp_epochs` | 40 | Increase the response gradient ceiling linearly from the first active epoch. |
| `maximum_gradient_ratio` | 0.2 | Bound the combined response gradient norm relative to the reconstruction gradient before joint clipping. |
| `norm_decay` | 0.95 | Decay for each branch's running gradient norm. |

### What the framework derives from TRAIN

For a fixed inventory of `N` cases and effective batch size `B` there are `ceil(N/B)` updates per epoch. The cycle counts optimizer updates continuously across epoch boundaries and process restarts. Each sampler shuffles its own groups and selects one pair uniformly within the next group. A missing branch leaves its quota unused. Without any eligible pairs the native task proceeds alone. A large eligible pool can still have poor spatial overlap, so inspect supported counts during training.

The [signed-change loss](src/honf_runtime/factual_response.py) uses the residual `((prediction_right − prediction_left) − (reference_right − reference_left)) / scale`. For each supported pair and field, sum squared residuals against physical masses and average over the declared reads. Within one branch and one update, the trainer takes the weighted mean over supported pair-field terms. An extra draw therefore increases coverage without automatically doubling the branch's weight.

The [gradient controller](src/honf_runtime/protected_response.py) reduces the contribution of a branch that opposes the native gradient and accounts for current and recent norms. When both branches have support, it also limits the structural contribution relative to the operating contribution and reduces it during conflict. The combined response vector is bounded before one shared clip and AdamW step. The bound concerns gradient norms. Momentum and weight decay also affect the actual parameter displacement.

### Thermal channel and wind farm examples

For these built-in readers install the corresponding package and supply its native data and recipe. The shared scientific fragment works with either case. Thermal uses a structured recipe with `training.local_horizon`, `training.microbatch_cases` and `training.effective_batch_size`. Wind and custom readers use `total_epochs`, `microbatch_size`, `effective_batch_size` and the `execution` block. Keep the original reader, split and field transforms for each case.

```bash
python -m pip install -e ./Case_ThermalChannel
python -m pip install -e ./Case_WindFarm
```

The table shows a 2,000-epoch setup with 500 native epochs and 1,500 joint epochs. These counts follow from the particular training inventories and input rules. They are examples for checking a new integration. Both cases begin parameter averaging at epoch 1,000 with a 50-epoch half-life.

| Quantity | [Thermal channel](Case_ThermalChannel/src/channelthermal/training/thermal_field_response.py) | [Wind farm](Case_WindFarm/src/windfarm/training/field_response.py) |
| --- | --- | --- |
| Native TRAIN scenes | 600 | 420 |
| Effective batch / microbatch / updates per epoch | 48 / 24 / 13 | 24 / 24 / 18 |
| Operating comparisons | Vary Reynolds number and viscosity at fixed layout and heat | Vary wind direction within the same layout |
| Operating pairs / groups / scheduled draws | 241 / 239 / 24,700 | 420 / 140 / 34,200 |
| Structural comparisons | Vary layout and heating together at fixed operating conditions and member count | Compare entire layouts at fixed wind direction on their shared wind-relative domain |
| Structural pairs / groups / scheduled draws | 1,312 / 114 / 6,500 | 210 / 210 / 9,000 |
| Native response fields | Velocity, pressure, vorticity, temperature by physical region and a flux proxy where supported | Volume velocity components `Ux`, `Uy` and `Uz` in m/s |
| Native prediction views | Equal mean of full and restricted reads | Full read |

Thermal structural pairs use common valid fluid locations. Surface or material measurements require physical correspondence. Wind compares components within the intersection of saved wind-relative cell-center domains. Neither example isolates the causal effect of moving one member. A dataset with isolated edits needs its own declaration and alignment test.

## Train, resume and evaluate

### Storage and execution

Use the `storage` block from the [portable recipe](configs/examples/analytic_field_response.json) with `mode="portable"` for a standalone field-response run. Set `output_root` to a dedicated directory on your filesystem. Relative paths use the launch working directory. The output may be the root itself or a child. New runs require empty targets. The preflight checks the resolved location, bytes already used under the root, estimated checkpoint and log growth, temporary atomic-save space and remaining free space. Set `max_output_bytes`, `max_peak_temporary_bytes` and `minimum_free_headroom_bytes` in bytes according to your model and checkpoint cadence. The example budgets are for the tiny CPU task. Existing managed recipes keep their original workspace policy.

For a flat recipe set `execution.checkpoint_epochs` to a sorted list of saved ages, `execution.latest_every` to the recovery interval, `execution.monitor_every` or `execution.monitor_epochs` to the validation cadence and `execution.curve_every` to 10. Optional `training.parameter_averaging` requires `start_epoch` and `half_life_epochs`. Device selection belongs on the command line. The following example assumes a custom `tools/train_pipe_network.py` launcher, a prepared 2,000-epoch recipe and a matching output root. Use `tools/relation_anchored_train.py` directly for the built-in datasets.

```bash
ENTRY=tools/train_pipe_network.py
DEVICE=cpu
RUN=runs/pipe_network
python "$ENTRY" inspect --recipe field_training.json --device cpu
python "$ENTRY" fit --recipe field_training.json --device "$DEVICE" --output "$RUN" --stop-after 500
python "$ENTRY" fit --recipe "$RUN/configs/resolved_config.json" --device "$DEVICE" --output "$RUN" --resume latest --stop-after 2000
python "$ENTRY" evaluate --recipe "$RUN/configs/resolved_config.json" --device "$DEVICE" --output "$RUN" --checkpoint latest --weights averaged
```

`--stop-after` is an absolute epoch. You can run directly to the horizon. On resume, use the same directory and saved recipe. To extend an eligible staged fit beyond the saved horizon, use `--resume latest --extend-horizon --stop-after 5000` with the saved recipe. The extension continues on the original optimizer schedule and sampling cycle. The original comparison budget in the provider identity describes the initial horizon. Use actual history counters to report additional draws. Select `--weights raw` unless parameter averaging has been configured and initialized.

### Memory and speed

The [runtime controls](src/honf_runtime/field_execution.py) keep device and execution settings separate from the model recipe. Eligible first-order training defaults to shared query–member indexing and fused operations on CUDA with the FP32 width-128 anchored reader and Triton. The portable default retains no decoder tiles. The CPU example uses the ordinary reader. Check `indexed_reader_eligible`, the stage flags and resolved retention threshold in the launch log.

Pass `--field-runtime configs/examples/memory_aware_field_runtime.json` to `fit` to try the [memory-aware profile](configs/examples/memory_aware_field_runtime.json) on any dataset. It makes all decoder tiles eligible for retention. Each launch sets the live allocation threshold to 60% of the smaller of the process allocator limit and the device's free memory plus this process's CUDA reservations. CPU execution retains no tiles under this profile.

```json
{
  "indexed_native": true,
  "indexed_response": true,
  "retention": 1.0,
  "checkpoint_above_fraction": 0.6
}
```

- `indexed_native` and `indexed_response` control indexing in their respective training stages. They leave validation and inference unchanged.
- `retention` sets the fraction of eligible decoder tiles. Zero favors recomputation. A value of one can save more backward work if memory permits.
- Choose either `checkpoint_above_fraction` or `checkpoint_above_bytes`. The decoder checks live allocation before retaining a tile. Leave room for a whole tile, backward work and allocator reservations. This threshold cannot guarantee that every workload fits.
- The fixed-byte [Thermal](configs/examples/thermal_field_runtime.json) and [Wind](configs/examples/wind_field_runtime.json) profiles reproduce specific measurements. Choose a faster measured configuration for the available hardware without changing the scientific identity. An ordinary resume reuses the last segment's settings unless you supply an explicit runtime file.
- Compare identical observations at the same checkpoint age on one device. Check complete epoch time in both stages, peak allocated and reserved memory, FP32 loss components, actual AdamW displacement and fresh-process recovery. The learned query–member set can change with age.

### Read the outputs

| Run-relative path | What to verify |
| --- | --- |
| `configs/resolved_config.json` | Reload this scientific recipe on resume. |
| `configs/experiment_identity.json` | Check provider identity, field scales, units, roles, support groups and planned draws. |
| `configs/metric_definitions.json` | Check column order, types, units, meanings and loss accumulation order. |
| `metrics/history.csv` and `metrics/validation.csv` | Inspect all epochs, native reconstruction, operating and structural counters, and validation rows. |
| `plots/training/loss_curves.png` and `plots/training/loss_curves.pdf` | Review sampled training losses and native validation. Use separate aligned evaluations for response quality. |
| `logs/active_process.json` and `logs/events.jsonl` | Confirm device, runtime settings and process segments. |
| `checkpoints/latest_model.pt` and `checkpoints/epoch_XXXX_model.pt` | Use trusted checkpoints. Resume restores named AdamW state, RNGs, samplers, averaging and reader state. |

In `metrics/history.csv`, the `work_counts.factual_operating_*` and `work_counts.factual_structural_*` columns separate draws, supported observations, raw gradients, clipping and movement. Divide accumulated raw losses and norms by `observed` updates for the branch. Divide joint diagnostics by `work_counts.factual_joint`. A positive gradient dot actual displacement indicates a first-order increase along that movement. It cannot attribute the effect to a single branch.

## Verify the integration

Run the focused CPU suite from the project root. The [restart test](tests/test_public_field_response.py) uses distinct processes for uninterrupted fitting, split fitting, saved-recipe resume and averaged validation. It compares exact model weights, optimizer, RNGs, sampler positions, averages, scientific columns and validation rows while excluding elapsed times.

```bash
python -m pytest -q tests/test_public_field_response.py tests/test_protected_response.py tests/test_factual_response.py tests/test_state_response_storage.py
```

For each new reader, keep a small reproducible test with the following checks.

1. Verify disjoint split IDs, physical masks and units. Reconstruct one reference manually from the native storage.
2. Run `inspect`. Match every TRAIN key, hand-check at least one allowed and one excluded pair and verify scales against a small direct calculation.
3. Check a positive, negative and measured-zero change. Swap endpoints and verify the signed response reverses while squared error stays fixed. Include a case with no common support.
4. Compare a single effective update with its microbatch decomposition. Check summed numerators and denominators, gradient clipping and the actual parameter displacement.
5. Run across the stage boundary, stop and resume from the saved configuration in a fresh process. Compare against an uninterrupted run. Check recovery with an active sampler as well as a native-only save.
6. Report reconstruction in physical units and per-field signed response on matched panels. Include pair counts, positive support, near-zero changes, errors by layout and the worst cases. Freeze the selected weights, inference mode and panels before opening held-out TEST.

### Troubleshooting and support

| Symptom | First check |
| --- | --- |
| No eligible pairs | Check canonical condition values, fixed inputs, measurement frame and split membership. An unsupported branch remains empty. |
| Many draws but few supported terms | Inspect physical overlap, interpolation stencils, masks and nonzero masses at matching locations. |
| Scale missing or zero | Verify field names and units, positive TRAIN mass and the native scale for constant fields. |
| Memory pressure | Lower retention or its live allocation threshold. Check peak reservation and the cost of a complete response update. |
| Resume rejected | Verify the exact run directory, saved recipe, provider identity and recorded definitions. Preserve previous histories when changing experiments. |

For a reproducible issue include the command, software versions, dataset logical ID and fingerprint, selected checkpoint and weight mode, configuration, run manifest if available, `environment/software.json` and the full traceback. Share data or weights only when authorized.

The 0.1.x patch series preserves schema-v1 configuration and checkpoint behavior. New required fields or changed tensor semantics require a new schema version. Historical unversioned Thermal checkpoints are trusted-local inputs to the compatibility loader. Deprecated aliases require a documented migration path before removal. `honf_inverse` remains unsupported in 0.1.x. The repository carries an all-rights-reserved notice. Contact the project owner before redistribution or licensing.

# Adaptive factual field training

For the shared fixed reconstruction prefix and independent operating and structural draws, use [One predictor for physical fields and measured changes](Protected_Factual_Field_Training.md). The single-pool policy described below remains available for existing adaptive runs.

Two scenes can describe the same equipment operated at two settings. Predict the full physical fields in both scenes with the same model. Compare the signed change at locations where the recorded observations have the same physical meaning. Continue native reconstruction on each case throughout training. An unchanged measured field is useful evidence. An unmeasured change supplies no target.

## Use an existing case

Use a fresh native relation-anchored field recipe for the public `tools/relation_anchored_train.py` entry point. Retain the case's TRAIN membership, optimizer, query budget, sampling seeds, full training horizon, native physical weights and output storage settings. Give the new run a distinct output. Set `training_profile` to `field_response`. Replace the historical `thermal_field_response`, `wind_field_response` and `supported_response` sections with a single `factual_response` object. For an adaptive run, the default settings need only the empty object.

```json
{
  "training_profile": "field_response",
  "factual_response": {}
}
```

Use `{"enabled": false}` inside that policy for a matched native-only control. Never attach two response objectives. Select evaluation members from the original splits using inputs only. Both supplied cases use explicit matched panels at about 10% by default. Set these case-owned panels in the recipe before fitting. Keep device choice in the runtime command. Run the public inspect command on the configured recipe to see the eligible pair count, independent group count, scales, units and views. Inspect does not start an optimizer.

```bash
python tools/relation_anchored_train.py inspect --recipe "$RECIPE" --device cpu
python tools/relation_anchored_train.py fit --recipe "$RECIPE" --device "$DEVICE" --output "$RUN" --stop-after "$REVIEW_EPOCH"
python tools/relation_anchored_train.py fit --resume latest --recipe "$RUN/configs/resolved_config.json" --device "$DEVICE" --output "$RUN" --stop-after "$NEXT_REVIEW_EPOCH"
```

The first scheduled raw native reconstruction score supplies the reference. Include early scheduled reviews in `training.monitor_epochs` for Thermal or `execution.monitor_epochs` for Wind. Two consecutive scores at most half the reference trigger response on the next epoch. A stop-only review does not advance this counter. Until activation the sampler draws nothing and the trainer skips paired label extraction and prediction. Lack of eligible TRAIN comparisons leaves native learning active. The shared policy supports immediate activation with `consecutive_reviews=0` for recovery checks.

## Add a native reader

A new case keeps its normal model, native objective, dataset and evaluation methods. Supply a bound `provider.factual_binding(*, sample_count, seed)` and call `attach_factual_response(model, provider, settings)` from the case's native task builder. A new command-line dataset still needs its own native dispatch. No shared field-name table or case-dependent optimization code is required.

1. Supply TRAIN-only inputs keyed by scene ID. Declare the assembly, independent group, compatibility, action value and type, changed and held inputs, records and controls. The shared `discover_operating_pairs` in `honf_runtime.supported_response_estimator` uses those inputs to separate factual alternatives from repeats. Expose eligible `id`, `group_id` and `source_kind="observed"` records in `binding.deck["factual_examples"]`. The sampler shuffles groups privately and chooses one eligible pair uniformly within each selected group. Do not infer physical comparability from row indices.
2. Set `binding.native_views` to the indices used by native training. Implement `binding.identity_payload()` with the physical meanings, units, scales, support, view order and counts. Implement `binding.example(model, record, epoch=...)` returning the two states' predictions and observations. Build each scene with its own prescribed inputs. Give ragged fields as an `observations` list. Each field has a unique `name`, `unit`, positive TRAIN `scale`, nonnegative `weight`, `resolution_floor`, differentiable `predictions[view,2,position]`, measured `references[2,position]`, Boolean `common_mask[position]` and nonnegative `masses[position]` that vanish outside support. Compact shared-coordinate fields may instead use the channel-last representation accepted by `supported_response_objective._fields`.
3. Supply location alignment, masks, quadrature, observation probabilities and physical units in the adapter. Include finite-population sampling correction in the final masses. Do not renormalize by their realized sum. Keep the model's output normalization separate from the scale for the physical error. Optional work counts include `scene_preparations`, `neural_queries` and `common_positions`.
4. Exercise missing support, zero changes, invalid mask entries, units, view order, independent groups and real recovery. Inspect learned behavior on matched training and held-out scenes. Report errors at each setting and errors in the change separately.

Thermal uses both native views and eight paired fields with their native measures. Its ninth, outside temperature, stays native only. Material and surface extraction prepares records only for native cells referenced by the interpolation terms, retaining the original cell IDs, row order and signed coefficients. Wind uses the full view of the three velocities on a common wind-relative volume with the native volume scales. All five native regions remain active. Once the targets have been read, the full-only factual path builds interpolation indices and weights without reading the target velocities a second time. It decodes only the full predictions. Historical paired objectives retain both views.

For an execution comparison, keep the same state, observations, masses, sampler order and device. Verify the field tensors used in the loss, signed losses, gradients, actual optimizer state and a fresh-process restart. Include native learning, validation, recording, curves and checkpoint writes when measuring complete epochs. A faster interpolation or auxiliary pass alone cannot establish the overall training speedup.

## Optimization and recovery

For each supported field, integrate the squared difference between predicted and measured changes divided by the squared physical scale. Average the declared native views, then take the weighted mean over supported fields. Unsupported draws have no auxiliary gradient. Exact zeros remain in the signed loss. The independent sampler contributes one pair to each active native update without an additional absolute-field term.

Let \(g_F\) be the accumulated native gradient and \(g_R\) the gradient of the signed loss. Let \(m\) track the exponential moving mean of \(\|g_R\|\) with default decay 0.95, initialized from the first observation. The detached multiplier is

\[
\lambda=\rho\,r\,[1+\min(0,\cos(g_F,g_R))]\,
\frac{\|g_F\|}{\max(\|g_R\|,m)}.
\]

The maximum gradient ratio \(\rho\) defaults to 0.20 and the ramp \(r\) rises linearly over 40 active epochs. Zero response or native norm yields zero weight. The total gradient receives ordinary global clipping and a single AdamW update. This controls preclip magnitude. It cannot guarantee that a particular finite AdamW displacement will improve an independent scene.

The saved provider state contains the trigger, norm history and private sampler. The native provider keeps its own state. A scheduled validation uses the native reconstruction objective. The recorded TRAIN total includes the actual weighted change term while the validation objective lists it as training-only. Use matched physical readouts for response comparisons. In the CSV, divide summed `factual_applied_ratio` by the number of native updates for the average contribution including inactive zeros. Divide `factual_clipped` by the same count for clipping frequency. A positive native gradient dot observed parameter displacement is a local first-order warning. Acceptance still requires measured field and response errors in the physical units.

## Measured joint changes on common physical support

Two scenes at the same operating setting may have both different member positions and different prescribed loads. Compare the change in fluid fields only where both scenes have valid physical observations. Do not align unrelated member labels. These data describe combined scene changes. They cannot isolate a single displacement or a load-only effect.

For a new Thermal run the optional top-level recipe setting `"factual_pair_support": "measured_joint_layout_and_heat"` includes these comparisons alongside the existing operating alternatives. Omitting the setting retains operating support alone. The shared input-only `discover_joint_pairs` helper accepts the adapter's declared position and load columns. Within each compatibility, operating tuple and record count it checks that both multisets changed across distinct source groups. Reordering rows is immaterial. Each eligible stratum contributes one sampling group. These groups may share source scenes with the operating groups, so statistical comparisons should still use physical layout IDs. The saved binding records the mixed pair digest.

An active optimizer update still draws one measured pair. All valid fields use the original scales, weights and gradient controller. Joint pairs have no material or interface comparisons. There is no extra allocation to replace missing observations. Inspect the realized pair counts and observation totals. Use the direct prediction for this mixed training experiment. The separate operating fit below requires compatible measurements within one assembly.

## Learn a common operating change when the observations support it

Some datasets encode the same physical change across independent layouts. Test this after training with the same native TRAIN binding. This optional step leaves the checkpoint, optimizer and neural predictions available for direct comparison.

```bash
python tools/fit_operating_component.py --checkpoint "$CHECKPOINT" --output "$COMPONENT"
```

By default about one tenth of the independent TRAIN groups are reserved using a reproducible draw. Use `--check-groups` with a JSON list of TRAIN group IDs when a matched evaluation panel already exists. No new validation or test cases enter the fit. The saved record contains the reader, physical units, group membership for checking, estimated coefficients if supported, and the reason for keeping native prediction otherwise. Reuse it with the same run and data binding. Choose the neural weight view separately.

For a scalar operating control, fit the measured field changes to differences of that control multiplied by an affine function of physical coordinates. Estimate one spatial coefficient vector per field. For each categorical action use differences of indicator vectors relative to the first category, so that reversing a pair reverses its predicted change and successive changes add consistently. Use the supplied common physical masses and weight each layout equally. Select the control with lowest total scale-normalized fitting error and check that choice once on disjoint TRAIN groups. A zero measured change is informative. Missing common observations, unresolved coefficient fits or a worst-pair error above the field's resolution on either subset leave the original predictor in service. The check can detect a relation at recording precision. It cannot distinguish causal effects of controls that move together.

When supported, the neural field is evaluated once at the observed TRAIN control tuple nearest the standardized center. Add the learned field change from that setting to the requested one. Each request needs only its own layout, controls and physical query locations. For a new reader, expose a target-only `binding.reference_snapshot` with aligned coordinates, common masks, masses, field definitions and the two observed states. Provide `provider.qualify_operating_component` and `provider.predict_operating_fields` only if the reader can change a complete input tuple without invalidating geometry or coupled field extraction. Otherwise the ordinary native predictor remains active. The reusable `reference_and_delta` and `physical_increment` functions support arbitrary control and coordinate dimensions.

```python
import json
from pathlib import Path
from honf_runtime.operating_component import predict_with_component

fit = json.loads(Path(component_path).read_text())
model.eval()
prediction, auxiliary = predict_with_component(
    provider, model, batch.scene_inputs, batch.receivers,
    model.architecture, "joint", epoch=epoch, fit=fit,
)
```

Before any fitted correction, the single-scene entry point compares the saved binding with the active reader's physical field definitions, scales, units, coordinate frame and measurement rules, support, view order and sampling settings. Native checkpoint readers build the input-only binding on first use. A missing or mismatched binding fails before prediction, even for the same recipe name. A matching binding can be reused at different checkpoint ages. Keep the same source data and held physical conditions throughout.

The Thermal adapter checks the extra outside-temperature observations and keeps velocity and curl together, and temperatures and flux together. It applies the independent physical change only at valid fluid cells. It uses complete observed control tuples and falls back to ordinary prediction for unsupported settings. Split mixed-support batches into single requests. The Wind reader changes the represented turbine coordinates with direction. The category fit is diagnostic and does not replace the neural prediction. For new cases compare the original and assembled predictions at the same age and locations before adopting a component. This procedure makes no claim about structural interventions.

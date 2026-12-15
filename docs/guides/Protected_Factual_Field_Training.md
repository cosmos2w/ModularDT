# One predictor for physical fields and measured changes

One model predicts the physical fields of one scene. To measure a response, call that model on each of two real scenes and subtract corresponding predictions in physical units. For example, two scenes may have the same pipes at two valve settings. Compare head and concentration at shared receivers. Two scenes with different pipes can also be compared at fixed valve setting wherever the physical observations have a common meaning. A missing comparison supplies no target. A measured zero change constrains spurious responses.

For the full path from raw arrays to a resumed fit, see [dataset setup and testing](../../SUPPORT.md). The [executable example](../../tools/example_field_response.py) uses synthetic measurements and needs no case dataset.

## Start with a native case

Use the case's fresh native HONF recipe, training membership, normalization, optimizer, physical objectives, fixed evaluation panels, storage and a new run name. For a flat recipe, merge `field_response_schedule()` at the top level. An existing case schema can merge [the shared fragment](../../configs/examples/protected_factual_response.json) instead and supply the total horizon in its native location. Remove historical response objectives. Device choice belongs to the runtime command.

```python
import json
from pathlib import Path

from honf_runtime.protected_response import field_response_schedule

recipe = json.loads(Path("native_recipe.json").read_text())
recipe.update(field_response_schedule(reconstruction_epochs=500, response_epochs=1500))
Path("field_training.json").write_text(json.dumps(recipe, indent=2))
```

```bash
python tools/relation_anchored_train.py inspect --device cpu --recipe field_training.json
python tools/relation_anchored_train.py fit --device "$DEVICE" --recipe field_training.json --output "$RUN" --stop-after 100
python tools/relation_anchored_train.py fit --device "$DEVICE" --recipe "$RUN/configs/resolved_config.json" --output "$RUN" --resume latest --stop-after 2000
```

Before fitting, inspect `provider.factual_response`. It lists eligible scenes, pairs and sampling groups, physical field scales and units, effective observations per branch, native membership and planned exposure. Verify the model and labels represent the same physical variables. During fitting the resolved recipe and provider identity travel with the run. To continue beyond the saved horizon, use the same fit command with `--resume latest --extend-horizon --stop-after 5000`. The active response cycle continues, the original learning-rate schedule remains in force and future checkpoint milestones occur every 100 epochs. Later ordinary resumes use the new horizon without the extension flag. Resume restores named AdamW moments, RNG, native and response samplers, averaging, the response cycle position and recent norms. The saved metric definitions own column and loss accumulation order.

## Add a case without changing the trainer

Use an ordinary native HONF provider implementing the [shared training protocol](../../src/honf_runtime/unified_training.py). The additional reader entry is `provider.factual_binding(sample_count=..., seed=...)`. For the public Python entry, register a callable returning the model and native provider. The callable takes `recipe, *, device, resume_payload`. For a new dataset string, use the flat native schedule keys `seed`, `architecture`, `effective_batch_size`, `microbatch_size`, `total_epochs`, and the native `execution` review settings. The existing built-in adapters retain their saved schemas. When executing a local entry from the checkout, put `tools` and `src` on the Python path.

```python
from relation_anchored_train import main
from water_network import build_native_reader

if __name__ == "__main__":
    raise SystemExit(main(factual_readers={"water_network": build_native_reader}))
```

The same entry accepts `inspect`, `fit`, `fit --resume latest` and `evaluate`. The caller supplies these parts of the binding.

1. List every original TRAIN scene once in `binding.deck["inputs"]`. Use stable IDs and describe all conditions that affect comparability, including the frame. Give `binding.deck["changes"]` the conditions required to change together for each supported branch. The framework groups on everything held fixed. It excludes repeats and requires each listed condition to differ. Use consistent canonical units, identifiers and types. A layout ID must denote an actual prescribed geometry. Never compare matching row numbers across unrelated assemblies as matching physical members.
2. Declare `binding.fields` and `binding.native_views`. Each physical field needs a name and unit. Supply the native TRAIN loss scale under `scale` or its native `train_std`. Otherwise expose `binding.train_observations()` yielding native TRAIN blocks with `source_partition`, `name`, `unit`, `values` and `masses`. The framework calculates population standard deviations by merging weighted centered moments in FP64. Set invalid masses to zero. Choose the same per-scene physical mass convention as reconstruction. An identically constant field requires a meaningful positive scale from the reader. Never substitute an arbitrary epsilon for a physical unit. Optional `weight` defaults to one. The resolution floor affects diagnostics only.
3. Implement `binding.example(model, record, epoch)`. Predict both scenes and extract differentiable named observations on corresponding physical receivers. Include a stable `binding.identity_payload()` describing membership, coordinate frame, physical quadrature, fields, source statistics and views. Include the comparison declaration in the binding identity. The shared trainer owns branch reduction, gradient control, sampler state and exposure recording.

```python
binding.deck = {
    "inputs": {
        "scene_01": {"source_partition": "train", "conditions": {"piping": 1, "valve": 20, "frame": "lab"}},
        "scene_02": {"source_partition": "train", "conditions": {"piping": 1, "valve": 40, "frame": "lab"}},
        "scene_03": {"source_partition": "train", "conditions": {"piping": 2, "valve": 20, "frame": "lab"}},
    },
    "changes": {"operating": ["valve"], "structural": ["piping"]},
}
binding.fields = [{"name": "head", "unit": "m"}, {"name": "solute", "unit": "mg/L"}]
binding.native_views = (0,)
```

Here the framework pairs 01 with 02 for valve response and 01 with 03 for piping response. The pair 02 and 03 changes both inputs, so it fits neither declaration. For specialized comparison rules a reader may supply measured `factual_examples` in the deck instead, with `id`, `left`, `right`, `source_kind="observed"`, `group_id` and `action_family`. Use `operating` or `structural` as family names or declare the adapter's existing structural families and operating action names.

Each element of the returned `observations` list has a field name, predictions shaped [view, 2, position], references [2, position], a Boolean `common_mask` and nonnegative `masses` [position]. Unsupported fields can be omitted. Set mass to zero outside the mask. Spatial quadrature includes any sampling correction, normalized by the full valid physical mass. Keep the source reference precision and use consistent units for predictions, references and scales. Fields may have different receivers. Report neural queries, scene preparations and common positions in `work_counts`.

## How the shared recipe uses support

With the supplied 2,000-epoch schedule the first 500 epochs fit only absolute fields. During the remaining 1,500 epochs every native update requests one operating pair. Every 15 consecutive updates four request one more operating pair and five others request one structural pair. Private, checkpointed group shuffles run across epoch boundaries. The framework calculates the draw budget using TRAIN membership, effective batch size, duration and available families. An absent branch has no cost in predictions or gradients. Empty support leaves native training active.

For each observation subtract the measured signed change from the predicted signed change and divide by its TRAIN field scale. Integrate the square with the supplied physical masses, average native views and weight each field as declared. Divide a branch by the total field weight with positive common mass over its draws. This preserves the reader's spatial integration and keeps two identical draws at the weight of one. Each pair releases its graph before the next one.

The current and exponentially averaged branch gradient norms determine detached coefficients. The larger norm sets the divisor. Each branch receives at most the ramped fraction of the native norm, attenuated for negative native alignment. On co-draws the structural contribution is capped at the operating norm and reduced for negative operating alignment. The combined response vector has a common ceiling of 20% after 40 active epochs. One global clipping operation and one AdamW update follow. The [implementation](../../src/honf_runtime/protected_response.py) and [case-independent tests](../../tests/test_protected_response.py) show the exact reduction and restoration rules.

`metrics/history.csv` separates the branch means, raw and applied norms, clipping, conflicts and each gradient's dot product with actual parameter displacement. Positive dots predict a local increase to first order. A larger weighted structural projection describes the observed movement. It cannot by itself attribute that movement to one objective because AdamW also uses earlier moments and weight decay. Divide branch sums by their observed update counts, and joint counts by the number of co-observations. The validation curve measures native reconstruction. Evaluate signed changes separately on the same physical cases at matched checkpoint ages.

## Physical limits of the built-in declarations

Thermal compares unchanged geometry and heating under changed operating conditions. For structural response it admits combined layout and heat changes at fixed controls and member count, on common valid fluid locations only. The native flow, temperature and flux scales are fitted on TRAIN. Wind uses the native TRAIN volume velocity scales for all three components. Same-direction whole layouts can differ in turbine positions, turbine count and represented domain. Their shared observation region is the intersection of the saved wind-relative centre boxes. Neither case supplies an isolated member intervention. Single-scene inference uses one native forward call with the chosen weights. No separately fitted correction is required by this training policy.

## Anchored reader execution

The learned organization determines how many members each physical query can read. Measure actual query–member counts and costs at comparable training ages. A later model can read a smaller set even with identical scenes, sampling and decoder code.

Fresh protected fits use shared indexing and fused kernels by default on eligible readers, for both the native prefix and response-active epochs. The public fit command accepts a separate JSON file for training execution. Use the [memory-aware configuration](../../configs/examples/memory_aware_field_runtime.json) on either case to base the cutoff on available memory. The [Wind](../../configs/examples/wind_field_runtime.json) and [Thermal](../../configs/examples/thermal_field_runtime.json) files reproduce earlier fixed settings. The following configuration makes every tile eligible below the threshold.

```json
{
  "indexed_native": true,
  "indexed_response": true,
  "retention": 1.0,
  "checkpoint_above_fraction": 0.6
}
```

```bash
python tools/relation_anchored_train.py fit --recipe field_training.json --output "$RUN" \
  --device "$DEVICE" --field-runtime configs/examples/memory_aware_field_runtime.json --stop-after 100
python tools/relation_anchored_train.py fit --recipe "$RUN/configs/resolved_config.json" \
  --output "$RUN" --device "$DEVICE" --resume latest --stop-after 2000
```

A fresh launch can also take these hints from `field_runtime` at the top of the template. The entry removes them before building the scientific recipe. An explicit runtime file replaces the hints. An ordinary resume reads the previous segment from `logs/active_process.json` even when given the original launch template. Older runs without a recorded policy keep their prior execution unless explicitly configured. The launch and resume events in `logs/events.jsonl` preserve each segment's settings and reader eligibility. Specify the actual device separately. Avoid combining field retention with the older native-only retention option.

The [runtime](../../src/honf_runtime/field_execution.py) covers one optimizer update, including the paired work and backward pass. Validation and inference use the ordinary reader. A true indexing flag enables reuse of the sorted query–member addresses across views, single-axis scalar gathers and fused additions and context reads. Automatic eligibility requires a CUDA FP32 anchored reader with width 128 and Triton. Each view retains its own member set, normalization, gate and context. The [paired execution tests](../../tests/test_anchored_training_execution.py) compare both views, gradients, counts, repeated addresses and actual optimizer displacement.

The portable default recomputes decoder tiles during backward. With the example above, the launcher counts free CUDA memory plus this process's reserved blocks, capped at its allocator allowance. It resolves 60% of that budget to a byte threshold once per launch, including on resume after a device change. CPU uses recomputation for a fractional cutoff. Set either `checkpoint_above_fraction` or `checkpoint_above_bytes`. The launch record contains both the requested policy and the resolved values.

At or above the threshold of live allocations, the next eligible tile switches to backward recomputation. A tile can cross the threshold. Leave room for its workspace, allocator reservations and validation. Set either indexing flag to false to disable the optimized read in that stage.

For a new workload, replay the same state with the same sampled observations on one device. Verify FP32 component losses and optimizer displacement, complete-epoch time, peak reservation, then save and resume in a new process. Compare early dense and mature sparse work separately. Record changes to execution in segment runtime files and preserve prior segment records.

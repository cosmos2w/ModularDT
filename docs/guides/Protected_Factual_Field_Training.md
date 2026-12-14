# One predictor for physical fields and measured changes

One model predicts the physical fields of one scene. To measure a response, call that model on each of two real scenes and subtract corresponding predictions in physical units. For example, two scenes may have the same pipes at two valve settings. Compare head and concentration at shared receivers. Two scenes with different pipes can also be compared at fixed valve setting wherever the physical observations have a common meaning. A missing comparison supplies no target. A measured zero change constrains spurious responses.

## Start with a native case

Use the case's fresh native HONF recipe, its original training membership, normalization, optimizer, physical objectives, fixed evaluation panels, storage and a new run name. Merge [the shared template](../../configs/examples/protected_factual_response.json) at the top level. Remove historical response objectives. Device choice belongs to the runtime command.

```python
import json
from pathlib import Path

recipe = json.loads(Path("native_recipe.json").read_text())
recipe.update(json.loads(Path("configs/examples/protected_factual_response.json").read_text()))
Path("field_training.json").write_text(json.dumps(recipe, indent=2))
```

```bash
python tools/relation_anchored_train.py inspect --device cpu --recipe field_training.json
python tools/relation_anchored_train.py fit --device "$DEVICE" --recipe field_training.json --output "$RUN" --stop-after 100
python tools/relation_anchored_train.py fit --device "$DEVICE" --recipe "$RUN/configs/resolved_config.json" --output "$RUN" --resume latest --stop-after 2000
```

Before fitting, inspect `provider.factual_response`. It lists eligible scenes, pairs and sampling groups, physical field scales and units, effective observations per branch, native membership and planned exposure. Verify the model and labels represent the same physical variables. During fitting the resolved recipe and provider identity travel with the run. Resume restores named AdamW moments, RNG, native and response samplers, averaging, the response cycle position and recent norms. The saved metric definitions own column and loss accumulation order.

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

## Optional acceleration for the anchored reader

The learned organization determines how many members each physical query can read. Measure actual query–member counts and costs at comparable training ages. A later model can read a smaller set even with identical scenes, sampling and decoder code.

For first-order training, scope the following runtime choices to the ordinary optimizer update, including the paired calculations and backward pass. The two context managers are independent. Indexing reuses the sorted query–member addresses across both views, and gathers scalar entries directly. CUDA FP32 readers with width 128 also use Triton to combine gathers with additions and to read already projected values without a second wide copy. The other widths and CPU readers use the native PyTorch arithmetic for the wide operations. The positive member set, normalization, gate and context for each view remain distinct.

```python
from honf_forward_core.interaction_reused_member_routing.anchored import (
    anchored_decoder_execution,
    anchored_training_execution,
)

with anchored_training_execution(runtime["indexed_training"]), anchored_decoder_execution(
    runtime["retention"], checkpoint_above_bytes=runtime["checkpoint_above_bytes"]
):
    result = run_update(*args, **kwargs)
```

Here `run_update` is the trainer's existing update callable. Leave inference outside the scope. The defaults preserve the existing execution. A retention of 1 makes each tile eligible to keep its activations. At or above the configured live allocation threshold the next eligible tile uses backward recomputation instead. Allow room for a complete tile and its backward workspace above this threshold. Peak reserved memory can be substantially higher. The [paired execution tests](../../tests/test_anchored_training_execution.py) compare both views, gradients, counts, repeated addresses and actual optimizer displacement.

For a new workload, replay the same state with the same sampled observations on one device. Verify FP32 component losses and optimizer displacement, complete-epoch time, peak reservation, then save and resume in a new process. Compare early dense and mature sparse work separately. Record changes to execution in segment runtime files and preserve prior segment records.

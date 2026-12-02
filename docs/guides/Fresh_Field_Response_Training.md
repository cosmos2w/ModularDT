# Fresh paired field-response training

This guide describes the maintained fresh-state path for two existing-scene prescriptions. Each scene retains its original inputs and saved physical fields. Both prescriptions predict the same two scenes at common physical positions and fit their absolute fields. The response prescription also fits the difference between those fields; the anchor prescription keeps that difference contribution at zero while recording its raw diagnostic. A pair can change several inputs and is not evidence of a single-factor intervention.

`configs/research/r17_17/` contains native-prefix and two paired-child recipes for Thermal TRAIN150 and Wind TRAIN72, plus corresponding selected-full templates for Thermal TRAIN600 and Wind TRAIN420. Select only one full-data prescription per case after the development comparison. All six substantive lineages are fresh seed-zero models with horizon 2000; the two development prescriptions per case share one literal ten-epoch native prefix. Counting those prefixes once gives 11,980 new epochs when all six reach 2000. The two full-data runs each start from a separate fresh model and their own calibration; no development or historical trained weights initialize them.

Thermal recipes retain the saved R17-4 native objective, input-selected pair deck, paired full/restricted reader, 1024 primary observations, 128 observations per source side, 24/48 physical/effective batch, and checkpointed tile 512. They schedule three and twelve pairs per epoch for TRAIN150 and TRAIN600. Their AdamW schedule holds 0.0003 through epoch 1000 and reaches 0.00003 at epoch 2000. The native-only first ten epochs and the paired children use the same schedule. The once-only calibration uses the scheduled epoch-10 pairs and their unique TRAIN scenes, with the absolute and difference gradients initially scaled to 0.25 and 0.10 of the native gradient norm. The added terms ramp through epoch 50.

Wind recipes retain the joint three-component velocity predictor, full organization-controlled reader, original five native role reductions, Q8192 training and Q4096 validation observations, physical/effective batch 24, input seed 42 and fresh initialization seed 0. The development and full recipes schedule two and eight independent auxiliary pairs per epoch, respectively. Their same-direction pairs use common wind-relative positions and saved volumes; they do not assert persistent turbine correspondence. Validation uses the fixed three-row or nine-row panel in the recipes. The development TRAIN panel uses the first nine fixed-membership rows and the full TRAIN panel uses the first 42 source-membership rows; both are input-selected before fitting. The development panel represents three layouts and is a limited sample.

The Wind recipes use checkpointed query tile 512. A TRAIN72 technical comparison started both tile settings from the same epoch-10 model and calibration, with the same native and auxiliary work and scheduled validation on the same device. Peak PyTorch-allocated accelerator memory fell from 18,975,654,400 bytes at tile 1024 to 10,515,291,136 bytes at tile 512. The median of three timed training epochs changed from 11.2389 to 11.1427 seconds, about 0.86% faster; the measured speed difference is small. This supports tile 512 for these runs through lower memory use, without a claim about full TRAIN420 speed or scientific quality. `tools/field_response_branch.py --technical-wind-tile-change` records a permitted 1024-to-512 child in the technical comparison; ordinary paired children preserve their prefix's setting.

Both cases initialize an FP32 parameter moving average at epoch 1000 and update it once per completed epoch thereafter, with a 50-epoch half-life. Raw weights and optimizer state continue training independently of the average. A saved raw checkpoint contains the recoverable averaging state; select raw or averaged weights only for inference and prepare organization from those selected weights.

## Launch and resume

These commands show the Thermal development path. Set `PYTHON` to the project environment interpreter and `DEVICE` to the selected logical device in the current runtime. Output locations resolve through the configured DATA2-backed workspace; the recipe's storage root must contain each run. Before launch, check the mounted storage, device ownership, aggregate disk budget and the applicable authorization. Use corresponding `Wind_Train72`, `Thermal_Train600`, or `Wind_Train420` recipe names for the other memberships.

```bash
RUN_ROOT=diagnostics/generated/r17_17_fresh_cross_case/training/thermal_development
PREFIX_NAME=Shared_Native_Prefix_Thermal_Train150_R17_17
ANCHOR_NAME=Paired_Absolute_Field_Anchors_Thermal_Train150_R17_17
RESPONSE_NAME=Local_Field_Response_Thermal_Train150_R17_17
RECIPE_ROOT=configs/research/r17_17

"$PYTHON" tools/relation_anchored_train.py fit --recipe "$RECIPE_ROOT/$PREFIX_NAME.json" --device "$DEVICE" --output "$RUN_ROOT/$PREFIX_NAME" --stop-after 10
"$PYTHON" tools/calibrate_field_response.py --recipe "$RECIPE_ROOT/$ANCHOR_NAME.json" --source "$RUN_ROOT/$PREFIX_NAME/checkpoints/epoch_0010_model.pt" --output "$RUN_ROOT/shared_thermal_train150_calibration.json" --device "$DEVICE"
"$PYTHON" tools/field_response_branch.py --recipe "$RECIPE_ROOT/$ANCHOR_NAME.json" --source "$RUN_ROOT/$PREFIX_NAME/checkpoints/epoch_0010_model.pt" --calibration "$RUN_ROOT/shared_thermal_train150_calibration.json" --output "$RUN_ROOT/$ANCHOR_NAME"
"$PYTHON" tools/field_response_branch.py --recipe "$RECIPE_ROOT/$RESPONSE_NAME.json" --source "$RUN_ROOT/$PREFIX_NAME/checkpoints/epoch_0010_model.pt" --calibration "$RUN_ROOT/shared_thermal_train150_calibration.json" --output "$RUN_ROOT/$RESPONSE_NAME"
"$PYTHON" tools/relation_anchored_train.py fit --recipe "$RUN_ROOT/$ANCHOR_NAME/configs/resolved_config.json" --device "$DEVICE" --output "$RUN_ROOT/$ANCHOR_NAME" --resume latest --stop-after 100
```

Resume the response child in the same way. Subsequent declared stops are 500, 1000, 1500 and 2000; keep the original saved recipe and optimizer horizon at every stop. Each child owns its own history and recoverable checkpoints, while the prefix and shared calibration stay unchanged. Evaluate raw and averaged weights at 1500 and 2000 on the same admitted panel, recording physical errors and full process cost separately. Retain the existing operating model unless the declared comparison supports replacement.

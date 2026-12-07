# Native Wind relation-anchored interface

`WindRelationAnchoredAdapter` retains individual native turbine records and predicts the three velocity components together. It uses a configurable three-dimensional environment lattice and trilinear query coverage. `state_payload()` and `from_state_payload()` preserve the adapter configuration and train-fitted transforms; pass the model state dictionary on reload. Scene batching pads and masks turbine records and preserves their original IDs.

`windfarm.training.relation_anchored_task.build_wind_relation_anchored_task(recipe, device)` accepts the historical `wind_relation_anchored_r15_2_v1` and `wind_relation_anchored_r15_2_v2` schemas with their original settings. The generic `wind_relation_anchored_v1` schema supports a declared 3-D environment shape, epoch horizon, query counts, query tile, and training and validation microbatches on the existing development or full-training membership. It retains seed 42, the native five-role objective, FP32, an effective batch of 24, and train-only normalization and calibration. The generic schema does not authorize a training run.

The following is a portable recipe template; replace the path placeholders with the existing local inputs and compatible train-fitted calibration files. Add execution and checkpoint settings required by the selected runner. `full_train1000` selects the existing full membership; for that protocol set the catalogue RAM bound to 137438953472 bytes and provide `existing_transform_cache`. The protocol name identifies the data binding; `total_epochs` is the explicitly declared horizon for the generic schema.

```json
{
  "schema": "wind_relation_anchored_v1",
  "dataset": "wind",
  "architecture": "relation_anchored",
  "protocol": "development",
  "seed": 42,
  "primary_queries": 4096,
  "validation_queries": 4096,
  "effective_batch_size": 24,
  "microbatch_size": 8,
  "validation_microbatch_size": 4,
  "gradient_accumulation": true,
  "total_epochs": 100,
  "precision": "fp32",
  "optimizer_bias_norm_exclusion": true,
  "query_tile_size": 1024,
  "catalogue_cache_ram_bytes": 34359738368,
  "environment_shape": [4, 4, 4],
  "data_root": "<native-data-directory>",
  "derived_root": "<native-derived-directory>",
  "pilot_root": "<existing-pilot-directory>",
  "role_scale_cache_dir": "<train-calibration-directory>",
  "existing_role_scale_cache": "<existing-train-role-scale-json>"
}
```

The physical microbatch is at most 24 and `gradient_accumulation` must be true exactly when it is smaller than 24. Query counts must cover all five protected roles. Existing calibration files must match their train data bindings or pass the documented exact replay checks. The native geometry catalogue must already be prepared: this provider reads verified entries without building or writing, and reports missing or incompatible entries. Legacy cache callers retain their existing fallback policy. Geometry, cache recipe, array precision, and native target sampling remain part of the existing data contract.

For Wind training, evaluation and recovery processes that retain native geometry catalogues, raise the soft open-file limit in the same shell that starts Python, for example `ulimit -n 8192; exec "$PYTHON" ...`. A tmux server can retain a different inherited limit, so setting it only in the client shell is insufficient. The existing full-membership workload exhausted a 1024-descriptor soft limit; descriptor exhaustion is propagated rather than treated as a cache miss.

## Physical contract and next experiment boundary

Coordinates use the source's wind-aligned frame in rotor diameters: streamwise x, crosswind y and vertical z. The adapter does not rotate them a second time. Wind direction remains a prescribed operating input. Each turbine retains its original ID, centre, rotor radius and hub height; environment records retain centre-box volume measures and support-boundary features. The shared core receives the prescribed operating context before contextual exchange and predicts all three velocity components jointly. Physical velocity is the saved TRAIN-fitted height profile plus the normalized residual times the saved residual scale and reference speed, in metres per second. A background profile is a case-owned output transform, not a separate learned flow head.

`windfarm.training.observation_response.WindObservationBinding` supplies the current optional base-scene observation path. It selects existing TRAIN scenes and interpolates their native physical velocities at shared supported coordinates, preserving source row identities, solve times and masks. Those scene differences may change several inputs and are not fixed-control edits or derivative labels. This path needs no separately solved edited-scene corpus. The existing CPU adapter and observation tests check interpolation, measures, original IDs, three-dimensional coverage, forward gradients and strict reload; they do not establish Wind prediction quality or transfer from Thermal.

`windfarm.training.field_response.build_wind_field_response_task` supplies the separate, narrower paired-field fitting path. It pairs existing rows with the same prescribed wind direction, samples at most 128 positions without replacement from at most 4096 input-selected common positions, and independently runs the full member reader for each scene. Both absolute terms and the field difference use the intersection of the two scenes' valid channels. Each sampled position carries its cell-volume weight divided by the full finite-population valid mass, corrected by the population-to-sample ratio; it is not normalized again after sampling. FP64 native interpolation coefficients are applied to promoted model predictions before the loss reduction; neural execution remains FP32. Small in-memory position, validity and interpolation metadata are bounded to 2 GiB, and no duplicate velocity fields or persistent response caches are created.

New profiles declare `initialization_seed` separately from native sampling `seed`. Set `validation_membership` to `full` for complete DEV24 or VALID90 scheduled validation. Native Q4096 observations come from saved CFD cell centres in the five role reductions. Keep the explicit approximately 10% TRAIN diagnostic rows and preserve historical narrow panels on resume. Use `tools/wind_field_response_evaluate.py --all-validation` to reevaluate a saved checkpoint on its whole declared validation split.

A freshly initialized model can start with the calibrated paired provider. The calibration uses only declared TRAIN rows and scheduled TRAIN pairs from the epoch-ten native prefix. With zero difference weight, the provider executes the auxiliary predictions and retains the raw difference diagnostic. `WindFieldResponseObjective.evaluate_pair` evaluates a finite set of common physical positions in bounded query chunks and returns predictions, saved references, masks and weights. The [fresh paired-field guide](../../docs/guides/Fresh_Field_Response_Training.md) describes checkpoint recovery and selected raw or averaged inference. See [receiver-specific contextual message reuse](../../docs/guides/Receiver_Specific_Message_Reuse.md) for the opt-in model operation.

`tools/wind_field_response_evaluate.py` measures the admitted native panel and explicitly supplied compatible pairs in physical units. When matching native measurements already exist, `--response-only` executes just the missing pairs, records no newly evaluated native metrics or queries, and retains each pair's physical errors and zero-change reference. It requires at least one admitted pair and cannot export a native row. Reuse saved native records only when their case IDs, sampling streams, query counts, role reductions and TRAIN scales match; keep that provenance separate from newly executed pair measurements.

## Organization capture and 3D display limits

`tools/wind_organization_capture.py` loads one selected raw or averaged checkpoint through the public model loader and prepares one explicitly admitted TRAIN or validation row. Supply 1–64 physical query positions in wind-relative rotor diameters and a zero-based environment-centre height layer. The scene and queries use prescribed geometry and controls; they do not consume saved physical fields. The public provider still loads its existing TRAIN-fitted transforms and calibration bindings. The capture saves original 3D M/E IDs, coordinates and measures, actual directed contextual stages and per-head coefficients, full and restricted prepared access, and the full-reader query trace as separate quantities. It neither performs fitting nor calls a physical solver.

```bash
ulimit -n 8192
"$PYTHON" tools/wind_organization_capture.py --recipe "$RECIPE" --run "$RUN" --checkpoint "$CHECKPOINT" --weights "$WEIGHTS" --device "$DEVICE" --split "$SPLIT" --row "$ROW" --query "$X_D" "$Y_D" "$Z_D" --z-layer "$LAYER" --output "$DATA2_OUTPUT_JSON"
```

The command writes a complete 3D JSON/NPZ capture and a separate XY-slice JSON/NPZ with the input format read by `tools/plot_honf_organization.py`. The slice keeps all turbine IDs projected into XY and only the original E receivers and E donors at the selected height. It saves each displayed address's omitted and retained mass and the omitted contextual donors without renormalizing any weight. Refer to the full 3D capture for all vertical layers and complete hyperedge intersections.

Render that saved slice without loading the model, for example with `"$PYTHON" tools/plot_honf_organization.py --scene "$WEIGHTS=$DATA2_SLICE_NPZ" --directory-key C_full --output "$DATA2_PLOT_DIR"`. Select `C_restricted` instead when examining restricted prepared access; the capture's query trace separately records the full-reader execution.

The standard plotter reads the saved slice metadata and labels every figure with the selected Wind height. Its captions identify the projected turbines and selected E layer, and its numerical evidence retains the omitted E mass for every displayed address and the omitted contextual donors. It cannot display the complete 3D layout or complete hyperedge intersections in one 2D view; use the full capture for those quantities. Preserve the visible height, projection, omission disclosure, actual stage direction and original IDs in any adapted report figure.

A future Wind experiment must declare the permitted turbine and environment controls, the exact coordinate and velocity-frame conventions, physical observation supports, source membership and TRAIN-only transforms. The current layout-edit interface permits horizontal centre changes while keeping hub heights and support bounds prescribed. It does not yet define a complete design request: editable controls beyond those centres, minimum spacing, allowed land/support regions, wind-direction scenarios, physical objective, feasibility margins and independent verification must be specified by that experiment. Reuse the existing adapter and observation interfaces; Wind fitting and inverse/design claims require their own authorized measured study.

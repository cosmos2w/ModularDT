# Generating a design from bounded observations

A request can specify a temperature interval, a pressure difference and an existing component. The generator samples any missing count and operating category once. Eight Euler updates move the remaining components and the model's local field and context estimates. The draw is written before a separate command can check it. No forward read, rejection, correction or optimization occurs during generation.

## Interfaces

The [shared generator](../../src/honf_inverse_core/assembly/network.py) takes public query coordinates, measures and signed support membership, variable-length bound tokens, allowable categories and any explicitly supplied records. Its dimensions come from [Spec](../../src/honf_inverse_core/assembly/types.py). Each component is exchangeable within the supported inventory. The first adapter has one component type and one independent categorical environmental variable. A case with continuous environmental degrees of freedom would need an additional flow state.

| Configuration | Design update | Supervised member distribution |
| --- | --- | --- |
| `Joint_Context_Flow_Geometry` | Joint attention with a predicted assignment bias in both directions | Distance to the observed centers |
| `Joint_Context_Flow_HONF` | Same joint attention | Coalesced teacher reads |
| `Shared_Query_Assembly_Geometry` | Common-frame proposals, weighted moments, component agreement and return messages | Distance to the observed centers |
| `Shared_Query_Assembly_HONF` | Same proposal exchange | Coalesced teacher reads |

Both controls use the same three TRAIN context vectors, role strengths, real field targets and measured availability. Only the member supervision changes. The geometry temperature matches mean assignment entropy over positive-mass multi-member TRAIN rows. Hungarian matching aligns clean free components to noisy slots once per compatible group. All query columns and original IDs follow that match. The proposal route also uses a component prior that sees records and time. Requests reach positions through the proposals.

The [Thermal loader and compiler](../../Case_ThermalChannel/src/channelthermal/inverse/assembly_bank.py) expect a prepared round root. Fitting uses `dataset/training_designs.jsonl`, `dataset/train_public_query_fields.npz`, `intervals/fit_requests.jsonl`, `intervals/fit_join.jsonl`, and the averaged epoch-2138 receipt and per-case archives in `teacher/train_targets/`. Generation only needs the inverse checkpoint, request, `dataset/kpi_requests.json` and `dataset/public_queries.json`. The [separate evaluator](../../Case_ThermalChannel/src/channelthermal/inverse/assembly_evaluation.py) also reads the factual TRAIN KPI table and design records for retrieval and copy checks. For admissible draws it rebuilds the candidate on its own supports and restores the pinned `teacher/latest_snapshot.pt` with averaged weights and full access.

## Running a segment or a single draw

From the project root use the project Python environment with SciPy and Matplotlib installed. Set `BANK` to the prepared round root, `RUN` to a new case-owned output location, `OUT` to a directory for the request and recorded proposal, and `DEVICE` to the runtime device. The example shows a two-epoch technical check. Use separate output directories for independent fits.

```bash
python tools/thermal_query_assembly.py --bank "$BANK" --device "$DEVICE" fit \
  --configuration Shared_Query_Assembly_HONF --run "$RUN" --stop-after 2
sed -n '8p' "$BANK/intervals/fit_requests.jsonl" > "$OUT/request.json"
python tools/thermal_query_assembly.py --bank "$BANK" --device "$DEVICE" draw \
  --run "$RUN" --request "$OUT/request.json" --seed 20261215 --output "$OUT/draw.json"
python tools/thermal_query_assembly.py --bank "$BANK" score \
  --draw "$OUT/draw.json" --output "$OUT/score.json"
```

Each requirement has an `observable` and at least one native-unit `lower` or `upper` bound. The optional `fixed` object accepts `count`, `count_range`, `re`, and either `member` or `members`. Supply each complete record as `[x, y, heat_power]`. Source-precision fixed records form the prefix of the exported design. Omitted choices are sampled within the observed marginal supports. Viscosity is derived during native reconstruction. The compiler reports `unsupported` and `conflict` before a draw. Absence of a TRAIN witness does not prove infeasibility.

Use the same seed and public request with `draw --intervene` and a distinct output path to reverse the free assignment columns during all generator updates. The design states stay in place at the intervention. Trajectory frames retain the initial state and states after updates 2, 4 and 8. Their assignment, strength, availability and proposal tensors are from the last block of the evaluation used for the update, with the initial frame showing the first evaluation. Proposal coordinates are fractions of the full domain and can be outside it. Remaining proposal attributes are in encoded units. Final member values and local physical hypotheses use source units. A replay success is a surrogate result. A saved TRAIN solution is a separate physical observation.

## Recording and recovery

Use the same fit command with `--resume` and an authorized later absolute `--stop-after`. The stop does not change the 20-epoch warmup or 1,000-epoch cosine schedule. Both choices are prescribed through epoch 200. Epochs 201–500 mix fixed and free choices with one supplied component on a quarter of eligible visits. The last phase emphasizes free designs. A singleton always keeps a free member during training. Request assessments are separate from the optimizer and must be run on the designated panel at the authorized review. There is no supervised validation total for these public-only requests.

The checkpoint under `checkpoints/latest.pt` owns numerical recovery. CSV order, units and loss accumulation come from `configs/metric_definitions.json`. The full history and initial/current PDF and PNG curves also resolve through `logs/`. The first epoch, every tenth epoch and every segment stop refresh the plots. The [fresh-process test](../../tests/test_assembly_recovery.py) is opt-in. With `ASSEMBLY_BANK`, a new `ASSEMBLY_RUNS` directory and optional `ASSEMBLY_DEVICE`, running that test consumes eight technical epochs across the two HONF-supervised routes. It checks uninterrupted training against resumption from the saved configuration with reordered JSON mappings, including visits, masks, optimizer, RNG, scheduler, training columns and values.

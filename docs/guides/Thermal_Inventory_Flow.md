# Changing an existing Thermal inventory

Start with an installed set of disks. Ask for more heat to leave through the top half of the outlet while limiting the change in volume flow. The [generator](../../Case_ThermalChannel/src/channelthermal/inverse/inventory_service.py) observes the source layout once with frozen HONF. Each of eight samples decides which disks survive, whether a disk is added, and which axes and powers can change. A flow then generates values for those free coordinates. Slots assigned to inactive coordinates copy the source exactly. The generator never reads the effects of its proposed edits.

## From a request to a saved ensemble

Use the project Python environment from the checkout root. Set `CHECKPOINT` to a trusted raw inventory checkpoint, `READ_SETTINGS` to the matching frozen Thermal reader settings, `REQUEST` to the JSON input, `OUTPUT` to a new destination and `DEVICE` to the runtime device. Pick the visible GPU outside the experiment configuration.

```bash
export PYTHONPATH="$PWD/src:$PWD/Case_ThermalChannel/src"
python tools/thermal_inventory_draw.py "$CHECKPOINT" "$READ_SETTINGS" "$REQUEST" "$OUTPUT" \
  --seed 20261219 --device "$DEVICE"
```

The reader settings give `round1` and `teacher`, including the checkpoint path and expected identity. A request contains `source`, `rows`, `packet_id` and `panel`. The last two fields identify the input for verification. Keep them out of model features. See the [case encoding](../../Case_ThermalChannel/src/channelthermal/inverse/inventory_encoding.py) and [physical operations](../../Case_ThermalChannel/src/channelthermal/inverse/inventory_packets.py) for the full records.

| Input | Meaning |
| --- | --- |
| `source` | Use a public source row with its source, family and capture IDs. Its ordered `member_ids` correspond to the rows of `members`, each giving x, y and heat power in case units. Preserve Reynolds number, allowed counts, power mode, power bounds, survival locks, axis locks and protected observation sites. Socket fixtures also provide seven sites and current occupancy. |
| `rows` | Each operation specifies a demand or guard on the **change** from the original. Include its physical scale, units, lower and upper bounds and closure flags. A null end is unbounded. For instance, `split` integrates upper minus lower streamwise heat transport on the outlet section and `flow` integrates streamwise velocity there. |
| `--seed` | One integer or the saved sequence of integers. The random streams for categorical sampling and continuous noise are separate. Reuse the same sequence and draw count to match the randomness across requests. |

The command writes one charged source read to `honf_attempts.jsonl`. The ordered eight entries of `draws.jsonl` retain decisions, probabilities, validity, repair status, exact powers, IDs and costs. `unordered_designs.json` gives the sorted legal member sets indexed by serialized input identity. Use the full ledger to count unsuccessful attempts and repeated designs. Nothing in either file certifies field performance.

For repeated requests, open the [reader](../../Case_ThermalChannel/src/channelthermal/inverse/inventory_reader.py) once and reuse the captured current state.

```python
from channelthermal.inverse.inventory_service import FieldPacket, InventoryGenerator, read_source

generator = InventoryGenerator.load(checkpoint, device=device)
snapshot = read_source(reader, source)
ensemble = generator.draw(snapshot, FieldPacket(tuple(rows)), seed=20261219)
```

## Independent verification

Use the same input identity in the prepared bank, with its converged source field. Set `BANK` to that bank, `PARITY` to the verified solver receipt, `DEMO` to the Thermal case solver checkout and `ATTEMPTS` to the available solver allowance, including retries.

```bash
python -m channelthermal.inverse.inventory_verification "$OUTPUT/draws.jsonl" "$BANK" \
  "$OUTPUT/verification" --parity "$PARITY" --demo "$DEMO" --workers 4 \
  --max-new-attempts "$ATTEMPTS"
```

The [verifier](../../Case_ThermalChannel/src/channelthermal/inverse/inventory_verification.py) seals the complete ledger before reading outcomes. It checks controls, copied axes, permissions, geometry and exact resource balance. It reuses eligible solved inputs and evaluates distinct legal changes. Rejections stay in the original draw positions. In `verification/scored.jsonl` the signed margins are in physical units. Every bound and support must pass. The [ensemble metrics](../../Case_ThermalChannel/src/channelthermal/inverse/inventory_metrics.py) measure separated pairs within one request and one model seed. Separation uses bounded assignment costs on position and power, including an unmatched-disk penalty. Equal counts and identical active sets are tracked separately.

## Fit and resume

A prepared round root holds the owned bank, frozen source observations and compiled training tables. Run [training](../../tools/thermal_inventory_fit.py) with a new output directory for the first segment. For example, with `ROUND` and `RUNS` set to those locations, run the first command, inspect the saved review, then run the second command to resume the same lineage.

```bash
python tools/thermal_inventory_fit.py "$ROUND" "$RUNS" --configuration Routed_Field_Flow \
  --seeds 0 --stop 100 --device "$DEVICE"
python tools/thermal_inventory_fit.py "$ROUND" "$RUNS" --configuration Routed_Field_Flow \
  --seeds 0 --stop 500 --resume --device "$DEVICE"
```

The absolute epoch stop leaves the 1,000-epoch schedule intact. The saved configuration, ordered metric definitions, optimizer, sampling streams and completed epoch govern the append. The case run exposes histories and training plots under `logs/`. The [network configurations](../../src/honf_inverse_core/assembly/inventory_network.py) separate route information from the [training path](../../src/honf_inverse_core/assembly/inventory_paths.py). The routed encoder aggregates signed paths by receiver region and represents environment donors with weighted physical features. The path operator uses the original receiver axis. At inference the continuous generator uses eight projected Euler updates on any nonempty free space. A seven-socket fixture uses the same set scorer over eligible occupancies and has no continuous degrees of freedom. Supplying a known survivor record, disrupting routes, restricting inventory and using zero noise are separate diagnostics.

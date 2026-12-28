# Relocating components under two priorities

Use one frozen physical model for both requests. A change in priority swaps the measurement that earns progress. A change in permission removes a mover from the proposal set and leaves the physical root intact.

## Thermal Channel

Supply a dense `FrozenThermalReader` with its normal charge ledger and a batch capacity of at least eight. Pass the original source record, including the unchanged individual loads, fixed-power bounds, original member order and axis locks. Identify the highest-load module and its nearest neighbor by their original IDs.

```python
from channelthermal.inverse.relocation import CoolingObserver, cooling_request
from honf_inverse_core.assembly.relocation import search_relocations, timed_delivery

observer = CoolingObserver(reader, source, receiver_ids, key=case_key)
results = {}
for priority in (0, 1):
    for policy in ("distance", "honf"):
        results[priority, policy] = search_relocations(
            observer, cooling_request(priority), observer.xy,
            observer.available, policy=policy, ordinal=ordinal,
        )
```

The observer interpolates temperature on both moving solids within 70% of the radius. Each positive interpolation weight must refer to a cell inside the intended solid. The third measurement integrates velocity at the fixed outlet. Cooling is the original temperature minus the new temperature. The target is one simulator unit, with at most 0.25 units of warming on the other module and an absolute flux change of at most 0.09629155. Record the source integrated over the actual cell counts separately on each mesh. Use `material_reference` in `channelthermal.inverse.spatial_verification` on independent solver fields.

## Wind Farm

Use `WindSite` with the same physical layout in three ordered source wind frames. Only the horizontal coordinates of permitted turbines may change. The receiver IDs stay fixed. All offsets and distances use rotor diameters in the original 270° frame.

```python
from windfarm.inverse.site_design import WindSite
from windfarm.inverse.site_request import inflow_request

site = WindSite(model, cases_by_wind, receiver_indices)
movers = [i for i in range(len(site.origins[0])) if i not in site.receivers]
result = search_relocations(
    site, inflow_request(priority), site.origins[0], movers,
    policy=policy, ordinal=ordinal, interchangeable=[movers],
)
decision = timed_delivery(result["snapshots"], deadline_seconds)
movement = result["bank"][decision["primary"]]["layout"]
```

The upstream box spans 1.5 to 0.5 diameters before the hub, with lateral and vertical half-widths of 0.5 diameter. Improving the three-wind mean by 0.05 m/s must preserve all six gains above or at −0.05 m/s. Charge three predictions per legal site. Treat provisional site geometry and velocity gains as forecasts until independent source review and physical checks. The versioned reader in `windfarm.inverse.site_reference` compares actual centers with the prescribed site, validates CFD arrays, measures both receivers, and checks three-wind physical identity before differencing.

## Compare decisions

Use the same physical ordinal, permissions, ordered movers, and paired signs for both policies. A common set of eight observations estimates directions. The next eight slots change how groups of movers are ranked. Twelve further slots fit local responses at two anchors. The bank includes the root, rejected attempts and duplicates. Every proposal is relative to that root. A fitted response only proposes motion. A new finite observation determines eligibility.

Use a whole completed prefix for a deadline decision. Include any case preparation preceding the search in the budget. The full search continues for diagnostic scoring. A hold occupies slot zero. A returned alternative has to pass the actual guards and physical distinctness test before counting as a second solution. Only declare interchangeable groups with identical physical attributes and permissions, excluding named and locked members. Remove the locked ID from both the permitted list and any interchangeable group.

Record the exact source controls, checkpoint, input identities, observations and decisions before exposing an independent assessment. Compare policies within each root first. Changes in learned path allocation demonstrate use of the paths. The evidence for improved delivery comes from the paired independent outcomes and their uncertainty.

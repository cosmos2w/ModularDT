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

## Proposing joint movements from a spatial request

For a stationary intake use `CoolingObserver(..., intake=True)` and `intake_request`. Thermal values are eight downstream temperatures, eight streamwise speeds, the two moving material temperatures and outlet flux. For a fixed wind installation use `InflowStripSite(site, locked=...)` and `strip_request("center")` or `strip_request("sides")`. The 48 measurements run through wind, receiver and lateral strip in that order. Both adapters integrate positive observation weights before any signed request. A lock changes the legal probe set and does not change the underlying field.

The editor accepts a root and exactly eight public attempts, including invalid attempts with explicit validity. It proposes a group of one or two original member indices and displacements in the unit disk. The conditional density covers movements before geometry checks. The first four group draws exclude earlier groups while possible. Each of the remaining four draws can reuse a group. A rejected candidate still consumes one slot.

The following callback uses a trusted local checkpoint from the pooled editor. The model weights and the normalization come from the same run. Supply a fixed ordinal from the input list and the same sampling seed for both spatial requests. Member positions use physical diameters. The two receiver indices refer to positions in the original ordered assembly.

```python
from channelthermal.inverse.relocation import intake_context, intake_request
from honf_inverse_core.assembly.relocation_editor import RelocationEditor, propose_relocations

editor = RelocationEditor(**checkpoint["dimensions"]).to(device)
editor.load_state_dict(checkpoint["model"])
editor.eval()
route = {"Organized_Field_Editor": "organized", "Geometry_Field_Editor": "geometry"}[
    checkpoint["configuration"]
]


def propose(request, prefix, available):
    context = intake_context(
        prefix, xy=observer.xy, power=source["members"][:, 2], reynolds=source["reynolds"],
        receivers=observer.indices, available=available, ordinal=ordinal, route=route,
        normalization=checkpoint["normalization"], members=30, fields=48,
    )
    return propose_relocations(editor, context, request, seed=[0, ordinal])


request = intake_request([0, 0, 1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0, 1, 1])
result = search_relocations(observer, request, observer.xy, observer.available,
                            policy=route, ordinal=ordinal, propose=propose)
```

For Wind substitute `windfarm.inverse.strip_design.strip_context`. Provide `frames=site.origins` and `supports` of shape (3, 2, 3) containing each frame's lower and upper bounds in diameters. Pass the site's two receiver indices and permitted movers. Omit the Thermal coordinate, load and Reynolds arguments. The Wind adapter transforms offsets once for each of the three frames. Use `measure_site(..., strips=True)`, `site_changes(..., field="strips")` and `screen_strip_changes` only with independently qualified returns when making physical claims.

## Preparing supervision

Use `relocation_menu.intervention_menu` before any prediction to prescribe the common and additional interventions. Evaluate each distinct physical identity, check support and keep all attempts. `relocation_targets.observed_menu` excludes holds, open-disk violations and near copies of public probes. Retain physical guards in each score and keep measured outcomes separate from forecast labels. `preference_targets` samples a useful group first and then a movement in that group. It also finds pairs that reverse relative preference under two requests with positive guard margins. A missing pair has zero weight.

Use `editor_losses` with `editor_epoch`, `editor_definitions` and `fit_multiregion`. The provider supplies identically padded contexts for both models. For each family, `requests` carries two signed requests from `request_rows`. For each source in forecast then measured order, `tested` marks observed groups, `indices` and `delta` identify two preferred movements followed by the two reversal movements, and `active` marks the two goals and one reversal. Group indices use `group_index` with padded member count. A repeated index denotes one member. The observed-group mask only affects training likelihoods. Deployment uses all permitted groups. Preserve the saved epoch order, scheduled family denominator, normalization, generator state and ordered loss definitions across restarts.

## Testing separate request preferences

Keep the two requested movements in the same order when scoring either request. For the first movement, subtract its log probability density under the second request from its log density under the first. Reverse the subtraction for the second movement. The default `editor_losses(..., preference="relative")` penalizes their sum, so a large positive change can offset a negative one. The `"bidirectional"` setting penalizes each contrast separately with half the combined log margin. The `"conditional"` setting gives equal weight to that penalty and its counterpart using only the displacement density given the movers. These objectives retain the same action space and term order.

For a targeted change to the reversing pair, call `selective_reversals(group, utility, margin, rng, selection="within")` on the scheduled visits. Merge the returned rows and movement indices into just the two reversal slots. Use `"preferred"` to require each winner to qualify for its own preferred set. Both settings require protective slack on both actions under both requests. Empty results leave the schedule unchanged.

For additional measured supervision, pass normalized gains and slack from the same physical observations to `signed_responses`. Store the result as `signed_indices` (group), `signed_delta` (two member vectors), `signed_direction` (positive for the first request) and `signed_active` (boolean). Use a valid dummy group and zero displacement for missing measurements. Only the measured source receives the extra conditional preference term. Record its definition and coverage separately from counts of reversing pairs. Preserve the physical evidence partition.

To test earlier access to a request, set `early_request=True` when constructing the editor and save this setting in checkpoint dimensions. Each request then biases the member attention over field observations by the absolute normalized goal weights before the usual fusion. All guard rows and the forward model stay unchanged. The repeated state encoding consumes extra work. Compare elapsed time and actual generated movements under identical sampling and legality rules. The probability assigned to an observed group during fitting uses a smaller denominator than the one used for an unrestricted draw.

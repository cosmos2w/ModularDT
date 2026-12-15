# Physical fields and learned organization

Each row follows one validation scene from its input objects through the learned relationships to a predicted field. The same predictor also evaluates a second scene to estimate how the field changes. Each case uses its own averaged weights at epoch 2,000, full access to the prepared member sets and the physical units restored by its reader. The measurements describe two validation pairs selected by their physical inputs.

![Heaters and turbines, selected member sets and corresponding temperature and velocity fields](honf_showcase.png)

Five heaters shape the temperature field in the top row. The 28 turbines below leave wakes in the streamwise velocity field. The horizontal arrows show the calculation order. The small arrows inside the sets show learned interactions. [PDF master](honf_showcase.pdf)

## Reconstructing the first scene

![Reference and predicted fluid temperature and streamwise velocity with signed errors and RMSE](relation_anchored_fields.png)

The thermal channel shows fluid temperature for scene `0283` at valid fluid positions with positive target weight. The wind farm shows streamwise velocity for `gen_0001_wd270` at the saved cell centers nearest hub height, 70.87 m above ground. Wind coordinates use the rotor diameter D = 80 m. [PDF master](relation_anchored_fields.pdf)

## Predicting the signed change

![Signed temperature response to layout and heat changes, and velocity response to a complete change of wind farm layout](relation_anchored_responses.png)

Each map subtracts the first field from the second at shared physical positions. Red indicates an increase and blue a decrease in the change maps. HONF prepares each scene independently. The error map subtracts the reference change from the predicted change. [PDF master](relation_anchored_responses.pdf)

- **Thermal channel.** From `0283` to `0287`, heater positions and supplied heat change together at fixed operating conditions (Re = 50). Only fluid positions valid in both scenes contribute. White holes exclude solid regions in either scene. Temperature and lengths use the source dataset’s units.
- **Wind farm.** From `gen_0001_wd270` to `gen_0011_wd270`, the entire layout changes from 28 turbines to 12 at a fixed 270° wind direction. On the same horizontal plane, the comparison uses first-scene cell centers covered by both volumes in their wind-relative coordinates. Identical trilinear interpolation weights map the second prediction and the second reference to these points. The comparison measures the combined effect of changing turbine positions and count.

| Quantity | Positions | RMSE | Relative L2 |
| --- | ---: | ---: | ---: |
| Fluid temperature | 7,831 | 0.785132 native units | 12.18% |
| Temperature change | 7,603 | 0.808218 native units | 25.44% |
| Streamwise velocity | 72,576 | 0.054482 m/s | 0.64% |
| Streamwise velocity change | 65,968 | 0.066484 m/s | 7.55% |

Each displayed position counts once. RMSE is the square root of the mean squared difference. Relative L2 divides the error norm by the corresponding reference norm. Predictions and references share a color scale per row. Signed errors cover the full range. The wind error maps use an inverse hyperbolic sine scale with a linear width of 0.06 m/s to show small errors near the wakes.

## How the model shares information

An object (M) represents a heater or turbine. An environment record (E) provides an address that queries can use to read original members. The thermal maps show all 192 addresses. The wind maps show all turbine positions in plan view alongside the 32 addresses of the environment layer nearest hub height at z/D = 0.790. This layer differs from the velocity observation plane. Omitting environment members at other heights leaves 60.6% of the original access weight across the displayed rows. These weights keep their original scale.

![Leading members by region, object participation and access weights for one source per case](relation_anchored_regions.png)

Each cell takes the color of its strongest positive member after excluding its own environment record. Each ring shows how that object's total access weight is distributed across the colored regions. Wind ring numbers are the original M indices. The star marks the object with the largest total access weight in the view, M0 above and M24 below. Cell intensity shows access to that object, with gray for zero. Dashed arrows show every positive outgoing object-to-object gate from the same source in the final exchange cycle. [PDF master](relation_anchored_regions.pdf)

![Overlapping sets of original members at selected addresses with arrows for learned object interactions](relation_anchored_hyperedges.png)

Each ellipse represents the members accessible from one environment address. Its color links to the same address on the physical layout. The center of each label determines its membership in the displayed sets. Ellipse area and the distance between labels have no physical scale. [PDF master](relation_anchored_hyperedges.pdf)

The [organization plotter](../../../tools/plot_honf_organization.py) selects up to three addresses from each scene by comparing normalized access patterns after removing self access. With distance at most 0.5 from a selected pattern, the examples cover 140 of 192 thermal addresses and 9 of 32 wind addresses. These drawings show selected intersections only. All positive object memberships and positive access to each address’s own record remain visible. Other environment records need weight at least 0.02 for display.

| View | Selected addresses and fraction of each row’s weight shown |
| --- | --- |
| Thermal channel | E48 (96.1%), E21 (97.8%), E177 (94.6%) |
| Wind farm, within the displayed layer | E112 (94.8%), E124 (93.4%), E20 (90.7%) |

The solid arrows show up to eight of the strongest incoming object-to-object gates, at most one per receiver, from the final exchange cycle. Arrows run from donor to receiver. Stroke widths increase at one third and two thirds. Gate strengths, prepared access weights and the final contribution at a particular query are distinct quantities. The [visualization guide](../../guides/Global_Hypergraph_Organization_Visualization.md) explains each view.

The source checkpoint SHA-256 prefixes are `efada876b5ae0204` for the thermal channel and `93af01b5599cf376` for the wind farm.

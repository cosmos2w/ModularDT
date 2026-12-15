# Project layout and compatibility

HONF occupies the repository root. The shared Python packages live in `src/`, physical data and adapters live in `Case_*/`, and reusable commands live in `tools/`. Case packages own units, normalization, geometry, targets and verification; shared model code does not infer those semantics from a model-family name.

## Installation and commands

Install the core and the case you use from an editable source checkout:

```bash
python -m pip install -e '.[dev,visualization]' -e ./Case_ThermalChannel
# Other case packages:
python -m pip install -e ./Case_WindFarm -e ./Case_ElectroThermal
python train.py --help
python evaluate.py --help
python tools/honf_research.py --help
python -m hetmf train --help
python -m pytest -q
```

Managed training/evaluation entry points use the source checkout because configurations and case schemas live beside the source. Core wheels expose Python model packages; external datasets, checkpoints, research reports and all source-tree launch profiles are not bundled. Configure each case's ignored dataset-location map from its checked-in example. Dry-runs inspect configuration and integration without starting an optimizer or a training run.

## Existing checkpoints and resume

The six public model-family names describe model choices. Package names, configuration keys, serialized architecture IDs, tensor names, normalization and physical laws remain part of the checkpoint contract. Use the matching case loader, original model configuration and saved normalization. Existing absolute external checkpoint/data paths are not rewritten; `project://` paths resolve relative to this repository root, independent of the shell's current directory.

Fresh `relation_anchored` and `relation_anchored_active` configurations share `DetailAnchoredMemberRoutingCore` in the mechanism module `interaction_reused_member_routing/detail.py`; the public configuration constructor selects the corresponding access measure. Loading uses a concentrated saved-schema dispatcher: historical anchored schemas reconstruct `AnchoredMemberRoutingCore`, while the detail-preserving schema reconstructs the shared Detail core. Saved architecture IDs and state-dictionary names remain exact. The former `r14` import path is a small re-export of that same class, rather than another implementation. Thermal adapters retain their saved adapter schema and normalizer and use this dispatcher when restoring their core.

Resume preserves case membership, input identity, optimizer/scaler, RNG, sampler, selection, schedule and complete history. Latest, best-field and literal epoch checkpoints remain distinct. A compatible load is not a completed continuation. See the [compatibility contract](architecture/compatibility.md) and [run-artifact guide](guides/Run_Artifacts_and_Monitoring.md).

The new `state_response` profile is opt-in at the recipe level and defaults to enabled within that profile; recipes without it retain their saved native or historical response objective. The retained R16-10 model, optimizer, RNG and objective state supports the original continuation semantics. The campaign-only `r16_10_actual_update` health telemetry is not continued in this source distribution; existing recorded history remains intact. Use the original research branch when that optional campaign instrumentation is required. The new profile still records its TRAIN-only response calibration.

The maintained contract suite covers all six families, original six-hyperedge/dense next-update resume, relation-anchored and unified-hypergraph task handoffs, case adapters and field/organization visualization. A historical numerical-digest test marks only its exact known mismatch as expected; a new mismatch still fails. CUDA and external-data checks require their declared resources. Consult the actual test output for the environment being used.

## Documentation figures and external resources

The [README asset index](assets/readme/README.md) lists the selected PNG/PDF pairs. They live under `docs/assets/readme/`, use relative links, preserve aspect ratio and state checkpoint source and figure purpose. Detailed field figures show measured physical errors; the opening figure is a conceptual information-flow illustration. Update this same directory for future README revisions. Numerical arrays, weights, full histories, generated reports and one-time scripts remain external to Git. The artifact hook allows only the curated README figure directory as an exception.

Datasets, checkpoints and output locations are machine-owned resources. Configure them explicitly on each host; do not assume that a maintainer's storage paths exist elsewhere. Existing workspace aliases may retain earlier directory names without changing their payloads. Local `docs/reports/` and `UpgradePlan/` archives are ignored and are not part of the source distribution.

## Local workspace organization

Use the Git root on HOME for editable source, maintained tests, public documentation and versioned recipes. Public guides belong in `docs/` and case documentation in `Case_*/docs/`. In the maintainer's local layout, `ModularDT/HONF_Proj` is the checkout and `ModularDT` is its containing folder. The ignored `docs/README.md` inside the checkout links to plans, reports and the two case Run indexes. Keep machine bindings and one-time helpers in ignored local paths. Treat frozen checkout snapshots as experiment provenance and keep editable work in HOME checkouts.

Use `YYYY-MM-DD_<round>_<descriptive_topic>__<branch_label>` for each new round. Take the date from the recorded round start in the project user's timezone. Register and reuse a stable readable label for each full Git branch, including its namespace. Use the branch basename for an unassigned label. When that label already belongs to another branch, qualify the new label with its namespace. Keep the same folder name for the editable plan under `UpgradePlan/`, the local report entry under `docs/reports/`, and the physical output root under `/data2/wanglz/ModularDT/rounds/`.

Index each round by its full branch and round name, with the date, exact source commit used by the run, and links to its plan, report and named runs. Record a separate delivery commit when needed. A completed run keeps its recorded source revision as the branch advances. Keep distinct entries when different branches reuse a round name. For detached historical sources, record the verified commit and mark the branch as unverified when its attribution is missing. Use documented dates and retain original run and checkpoint names for historical entries.

Keep `runs/`, `evidence/`, `report/` and disposable staging under their owning round when used. Give new runs dated, descriptive names and record their branch through the owning round. The branch-aware paths apply to new rounds. Index existing folders by their recorded provenance and preserve historical paths used by readers.

Keep one physical copy of each report bundle with its Markdown, PDF, PNG previews and corresponding PDF masters. Keep report figures and captions adjacent to the source. Reference the numerical evidence from the bundle and keep it in the owning round's evidence location. Preserve relative report and figure paths when relocating a bundle. Verify images, figure masters and report links through both the intended local entry and any compatibility route after moving it.

Under each case's `Trained_Results/<case>/HONF_Forward_Runs/`, keep the current predictor and established comparison runs directly accessible. Preserve the classics listed by each case, including earlier routing, dense and joint-field baselines. Show the selected ages in the index. Archive other formal runs in dated round groups beneath `_bk/`. Point current readers to the archived aliases before removing the old shortcuts. Check both the stored and resolved symlink target, its filesystem and its logical owner before changing or creating a storage link. Keep existing source datasets and shared caches bound to their verified locations.

Name browsing links `<round>_<NN>_<short_description>` with the full round ID first and a two-digit first-launch number, as in `R17-19_07_Full_Factual_Response`. Restart the sequence at `01` for each case and round. Order distinct launched trajectories by their earliest recorded process launch, including failed launches and separate children. A prepared configuration has no launch number. Reuse the link when the same trajectory resumes or changes devices. Keep any top-level shortcut identical to the round link. Preserve the physical run directory, literal model identity and checkpoint contents. Record the first launch evidence, training membership, recipe, initialization, runtime and device history, achieved age, disposition and original target in the round index. Verify the links and dependent references after each change.

Give each adopted run a direct symlink to its original payload at the case’s `HONF_Forward_Runs/` top level using its round alias. In the first table of the case README, link directly to the run and its selected checkpoint with relative paths. State the round, epoch, raw or averaged weights, and approved use. Preserve direct access to the established comparison checkpoints when changing the current selection. Verify the intended targets using both the browsable workspace path and the resolved storage path. Normalize relative links before following symlinks as an editor would.

Inventory moves by source, destination, type, actual target and dependent readers. Check active owners before moving, preserve byte-identical content where a loader verifies it, and verify useful aliases and checkpoint loads afterward. For deletion, record the exact allowed files and retained copies, then independently recheck identity, ownership, open handles and downstream references. Store the mapping, cleanup receipt and capacity figures in ignored diagnostics. For Git delivery, inspect the entire outgoing range and use the artifact hook and the published-file rules in `AGENTS.md`.

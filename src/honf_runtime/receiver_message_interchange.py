"""Frozen joint-head exchanges on corresponding physical observations with active receiver controls."""
from __future__ import annotations

import numpy as np
import torch


def common_receiver_permutations(sides):
    memberships = []
    for org, query, _ in sides:
        scene = org.scene
        used = query.anchor_indices[0][query.anchor_weights[0] > 0].unique().tolist()
        memberships.append(
            {
                int(scene.environment_ids[0, i]): (
                    i,
                    float(scene.environment_measure[0, i]),
                    tuple(scene.environment_coordinates[0, i].tolist()),
                )
                for i in used
                if scene.environment_mask[0, i] and scene.environment_measure[0, i] > 0
            }
        )
    shared = sorted(
        i for i in memberships[0].keys() & memberships[1].keys() if memberships[0][i][1:] == memberships[1][i][1:]
    )
    pair = next(
        ((a, b) for k, a in enumerate(shared) for b in shared[k + 1 :] if all(m[a][1] == m[b][1] for m in memberships)),
        None,
    )
    if pair is not None:
        pairs = [pair, pair]
        criterion = "identical physical environmental receiver IDs, coordinates and measures"
        probe_index = None
    else:
        # For different native lattices, the same physical query may use
        # different environmental receivers. Exchange two actually active
        # equal-volume receivers at that query independently in each scene.
        pairs = []
        anchors = [(q.anchor_indices[0].tolist(), q.anchor_weights[0].tolist()) for _, q, _ in sides]
        reverse = [{v[0]: k for k, v in inventory.items()} for inventory in memberships]
        for probe_index in range(len(anchors[0][0])):
            chosen = []
            for (indices, weights), ids, inventory in zip(anchors, reverse, memberships):
                ranked = sorted(
                    {
                        ids[i]: w for i, w in zip(indices[probe_index], weights[probe_index]) if w > 0 and i in ids
                    }.items(),
                    key=lambda item: (-item[1], item[0]),
                )
                selected = next(
                    (
                        (i, j)
                        for k, (i, _) in enumerate(ranked)
                        for j, _ in ranked[k + 1 :]
                        if inventory[i][1] == inventory[j][1]
                    ),
                    None,
                )
                if selected is None:
                    break
                chosen.append(selected)
            if len(chosen) == len(sides):
                pairs = chosen
                break
        if not pairs:
            return {}, []
        criterion = "same physical query, same environmental role and equal within-scene physical measure"
    permutations = []
    matched = []
    for (org, _, _), inventory, local_pair in zip(sides, memberships, pairs):
        left, right = (inventory[i][0] for i in local_pair)
        slots = torch.arange(org.scene.num_environment_tokens, device=org.scene.environment_ids.device)[None]
        slots[0, left], slots[0, right] = right, left
        permutations.append(slots)
        matched.append([dict(original_id=i, measure=inventory[i][1], coordinates=inventory[i][2]) for i in local_pair])
    return dict(criterion=criterion, probe_index=probe_index, receivers_by_scene=matched), permutations


def measure_changes(core, sides, references, names, units):
    inputs, native = [], []
    work = []
    for org, q, physical in sides:
        head = core.decode_head_inputs(org, q, read_mode="full")
        direct = core.decode(org, q, intervention={"read_mode": "full"})
        reconstructed = core.evaluate_head_inputs(head)
        torch.testing.assert_close(reconstructed, direct.joint_fields, atol=1e-6, rtol=1e-5)
        inputs.append(head)
        native.append(physical(direct.joint_fields).detach().double().cpu().numpy())
        scene, capture = org.scene, org.receiver_specific_message
        work.append(
            dict(
                preparation=org.work_counts,
                native=direct.work_counts,
                head_inputs=head.work_counts,
                self_max_abs=float((reconstructed - direct.joint_fields).abs().max()),
                source_stage=capture.stage_identity,
                original_member_ids=scene.module_ids[0, scene.module_mask[0]].tolist(),
                original_receiver_ids=scene.environment_ids[0, scene.environment_mask[0]].tolist(),
                query_count=q.num_queries,
            )
        )

    def array(i, m):
        return sides[i][2](core.evaluate_head_inputs(inputs[i], m)).detach().double().cpu().numpy()

    q0, q1 = sides[0][1], sides[1][1]
    aligned = torch.equal(q0.coordinates, q1.coordinates) and torch.equal(inputs[0].query_mask, inputs[1].query_mask)
    changes = {"full_physical_prediction": native[1] - native[0]}
    combinations = {}
    pair = {}
    if aligned:

        def swap(label, messages):
            u00, u10 = array(0, messages[0]), array(1, messages[0])
            u01, u11 = array(0, messages[1]), array(1, messages[1])
            for name, data in (
                ("message_source_context", u01 - u00),
                ("message_target_context", u11 - u10),
                ("ordinary_source_message", u10 - u00),
                ("ordinary_target_message", u11 - u01),
                ("interaction", (u11 - u10) - (u01 - u00)),
                ("full_change", u11 - u00),
            ):
                changes[label + "_" + name] = data
            for tag, data in zip(
                ("source_source", "source_target", "target_source", "target_target"), (u00, u01, u10, u11)
            ):
                combinations[label + "_" + tag] = np.sqrt(np.mean(data**2, axis=0)).tolist()

        swap("matched", [head.receiver_message for head in inputs])
        pair, permutations = common_receiver_permutations(sides)
        controls = [("head_mean_norm_matched", [dict(message_contrast="head_mean_norm_matched")] * 2)]
        if pair:
            controls.append(("receiver_reassignment", [dict(message_receiver_permutation=p) for p in permutations]))
        # Message-off has only one distinct state for each ordinary context.
        changes["message_off_full_change"] = array(1, torch.zeros_like(inputs[1].receiver_message)) - array(
            0, torch.zeros_like(inputs[0].receiver_message)
        )
        for label, settings in controls:
            messages = []
            for i, ((org, q, _), setting) in enumerate(zip(sides, settings)):
                control = core.decode_message_only(org, q, read_mode="full", intervention=setting)
                work[i][label] = dict(
                    counts=control.work_counts,
                    altered_active_queries=int(
                        ((control.message - inputs[i].receiver_message).abs().amax(-1) > 0).sum()
                    ),
                )
                messages.append(control.message)
            swap(label, messages)
    ref0, ref1 = references
    target = ref1.astype("d") - ref0.astype("d")
    metrics = {}
    for f, (name, unit) in enumerate(zip(names, units)):
        valid = np.isfinite(ref0[:, f]) & np.isfinite(ref1[:, f])
        if not valid.any():
            metrics[name] = {"valid_points": 0, "unit": unit}
            continue
        truth = target[valid, f]
        norm = float(np.sqrt(np.mean(truth**2)))
        floor = np.finfo(np.float32).eps * sum(np.sqrt(np.mean(v[valid, f].astype("d") ** 2)) for v in (ref0, ref1))
        entries = {}
        for key, value in changes.items():
            x = value[valid, f]
            entries[key] = dict(
                rms=float(np.sqrt(np.mean(x**2))),
                physical_change_rmse=float(np.sqrt(np.mean((x - truth) ** 2))),
                projection_on_physical_change=float(np.mean(x * truth) / norm) if norm > floor else None,
            )
        metrics[name] = dict(
            valid_points=int(valid.sum()),
            unit=unit,
            observed_rms=norm,
            resolution_floor=float(floor),
            resolved=bool(norm > floor),
            effects=entries,
        )
    return dict(
        aligned_decoder_positions=aligned,
        receiver_reassignment=pair,
        receiver_swap_original_ids=[
            [item["original_id"] for item in row] for row in pair.get("receivers_by_scene", ())
        ],
        work=work,
        head_corner_rms=combinations,
        metrics=metrics,
    )

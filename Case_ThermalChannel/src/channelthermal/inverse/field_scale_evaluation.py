"""Score scale calibration and within-scale edit choice after public generation."""

import numpy as np

from .field_scale import THERMAL_SCALE_CLASSES, edit_scale


def _probability_scores(prediction, target):
    supported = target > 0
    unsupported = float(target[(prediction == 0) & supported].sum())
    return dict(total_variation=float(.5 * np.abs(prediction - target).sum()),
                squared_probability_error=float(np.square(prediction - target).sum()),
                cross_entropy=None if unsupported else float(-target[supported] @ np.log(prediction[supported])),
                unsupported_target_mass=unsupported)


def score_scale_draws(source, draws, target_layouts, probabilities, *, assigned_answers=None):
    """Evaluate one request using exact layouts and optional matched answer indices.

    An assignment of -1 denotes an unassigned public proposal. The caller
    supplies assignments from the existing fixed-neighborhood evaluator.
    """
    draws = tuple(draws)
    laws = np.asarray(probabilities, dtype=float)
    teachers = tuple(edit_scale(source, layout) for layout in target_layouts)
    if (not draws or laws.shape != (len(teachers),) or not np.isfinite(laws).all()
            or (laws < 0).any() or laws.sum() <= 0):
        raise ValueError("Expected public proposals and a complete finite target law")
    laws = laws / laws.sum()
    classes = THERMAL_SCALE_CLASSES
    size = len(classes)
    expected = np.asarray([item.index for item in teachers])
    target_control = np.asarray([item.control_magnitude for item in teachers])
    target_spatial = np.asarray([item.spatial_distance for item in teachers])
    actual = tuple(edit_scale(source, value["initial"]["members"]) for value in draws)
    observed = np.asarray([item.index for item in actual])
    actual_control = np.asarray([item.control_magnitude for item in actual])
    actual_spatial = np.asarray([item.spatial_distance for item in actual])
    has_gate = "scale" in draws[0]
    if has_gate:
        intended = np.asarray([classes.index(value["scale"]["intended_class"]) for value in draws])
        used = np.asarray(draws[0]["scale"]["probabilities"], dtype=float)
        learned = np.asarray(draws[0]["scale"]["learned_probabilities"], dtype=float)
        if any(not np.array_equal(used, value["scale"]["probabilities"]) for value in draws):
            raise ValueError("A request's draw group must use one declared scale marginal")
    else:
        intended, used, learned = None, None, None
    menus = np.bincount(expected, laws, minlength=size)
    counts = np.bincount(observed, minlength=size)
    if assigned_answers is not None:
        assigned_answers = np.asarray(assigned_answers, dtype=int)
        if (assigned_answers.shape != observed.shape or (assigned_answers < -1).any()
                or (assigned_answers >= len(laws)).any()):
            raise ValueError("Each recorded assignment must be an answer index or -1")
    confusion = None if intended is None else np.bincount(intended * size + observed,
                                                         minlength=size * size).reshape(size, size).tolist()
    bands = {}
    for scale, label in enumerate(classes):
        teacher_mask = expected == scale
        in_band = observed == scale
        selected = None if intended is None else intended == scale
        distinct = {tuple(sorted(map(tuple, draw["initial"]["members"])))
                    for use, draw in zip(in_band, draws, strict=True) if use and draw["initial"]["legal"]}
        bands[label] = dict(
            target_mass=float(menus[scale]),
            achieved_draws=int(counts[scale]),
            intended_draws=None if selected is None else int(selected.sum()),
            target_control=None if menus[scale] == 0 else float(target_control[teacher_mask] @ laws[teacher_mask] / menus[scale]),
            target_spatial=None if menus[scale] == 0 else float(target_spatial[teacher_mask] @ laws[teacher_mask] / menus[scale]),
            achieved_control=None if not in_band.any() else float(actual_control[in_band].mean()),
            achieved_spatial=None if not in_band.any() else float(actual_spatial[in_band].mean()),
            control_for_intended_scale=None if selected is None or not selected.any() else float(actual_control[selected].mean()),
            spatial_for_intended_scale=None if selected is None or not selected.any() else float(actual_spatial[selected].mean()),
            distinct_legal_implementations=len(distinct),
        )
        if assigned_answers is not None:
            indices = np.flatnonzero(teacher_mask)
            assigned = assigned_answers[in_band]
            matched = np.bincount(assigned[assigned >= 0], minlength=len(laws))[indices]
            target = laws[indices] / menus[scale] if menus[scale] else None
            frequencies = matched / counts[scale] if counts[scale] else None
            order = None
            if target is not None and frequencies is not None:
                left, right = np.triu_indices(len(indices), 1)
                known = np.sign(target[left] - target[right])
                predicted = np.sign(frequencies[left] - frequencies[right])
                labelled = known != 0
                order = dict(eligible=int(labelled.sum()), correct=int((labelled & (known == predicted)).sum()),
                             tied=int((labelled & (predicted == 0)).sum()))
            bands[label]["within_scale"] = dict(
                answer_indices=indices.tolist(),
                target_probability=None if target is None else target.tolist(),
                assigned_frequency=None if frequencies is None else frequencies.tolist(),
                outside_draws=int(len(assigned) - matched.sum()),
                ordering=order,
            )
    return dict(classes=classes, bands=bands, target_control_only_mass=float(laws[[v.control_only for v in teachers]].sum()),
                achieved_control_only_draws=int(sum(v.control_only for v in actual)), confusion=confusion,
                gate=None if used is None else _probability_scores(used, menus),
                learned_gate=None if learned is None else _probability_scores(learned, menus),
                achieved=_probability_scores(counts / len(draws), menus))

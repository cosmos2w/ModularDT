import numpy as np

from channelthermal.inverse.spatial_conditions import FACTOR_MASK, NX, cell_rectangle, legacy_functional
from channelthermal.inverse.spatial_response_pairs import build_pairs
from channelthermal.inverse.spatial_templates import rectangle_reservations, training_templates


def _train_fixture():
    _, _, _, _, retained = training_templates()
    eligible = [
        cell_rectangle(*origin) for origin in retained
        if origin[2:] == (8, 8) and FACTOR_MASK[np.ix_(cell_rectangle(*origin), (0, 1, 2, 4))].all()
    ]
    left = eligible[0]
    right = next(sites for sites in eligible if set(left).isdisjoint(sites))
    sources = [{"source_id": f"train_{case}"} for case in range(3)]
    begin = np.array([0, 0, 0, 1, 2])
    end = np.array([0, 1, 2, 1, 2])
    shape = (len(sources), *FACTOR_MASK.shape)
    fields = np.zeros(shape)
    masks = np.zeros(shape, dtype=bool)
    masks[:, list(left + right)] = FACTOR_MASK[list(left + right)]
    for operation in ("flow", "pressure_drop"):
        for term in legacy_functional(operation).terms:
            masks[:, term.site, list(term.factors)] = True
    fields[1, left, 4] = 2.0
    fields[2, right, 4] = 2.0
    scales = {
        "families": {"velocity|mean|8x8": 1.0, "temperature|mean|8x8": 2.0},
        "operations": {"flow": 1.0, "pressure_drop": 1.0},
    }
    return sources, begin, end, fields, masks, scales


def test_response_pairs_keep_a_physical_switch_and_hold_level_labels():
    sources, begin, end, fields, masks, scales = _train_fixture()
    choices, summary = build_pairs(sources, begin, end, fields, masks, scales)
    assert len(choices) == 3
    assert summary["distinct_selected_contrast_rows"] == summary["distinct_selected_half_scale_guarded_contrast_rows"] == 1
    assert summary["selected_contrast_rows"] == summary["selected_half_scale_guarded_contrast_rows"] == 2
    assert summary["hold_only_sources"] == summary["hold_only_sources_with_level_labels"] == 2
    assert len(choices[0]) == 4
    assert np.array_equal(choices[0][0], choices[0][1])
    assert {tuple(row) for row in choices[0][2:, :2]} == {(0, 1), (0, 2)}
    reserved, _ = rectangle_reservations()
    for i, table in enumerate(choices):
        assert table.dtype == np.int64 and table.shape[1] == 130
        for first, second, *sites in table:
            assert begin[first] == begin[second] == i
            assert set(sites[:64]).isdisjoint(sites[64:])
            for origin in (sites[0], sites[64]):
                assert (origin % NX, origin // NX, 8, 8) not in reserved
            assert masks[np.ix_((i, end[first], end[second]), sites, (0, 1, 2, 4))].all()
    first, second, *sites = choices[0][0]
    assert [first, second] == [1, 2]
    assert fields[end[first], sites[:64], 4].mean() == fields[end[second], sites[64:], 4].mean() == 2.0
    assert fields[end[first], sites[64:], 4].mean() == fields[end[second], sites[:64], 4].mean() == 0.0
    assert choices[1][0, :2].tolist() == [3, 3]
    assert choices[2][0, :2].tolist() == [4, 4]


def test_obstructed_cross_score_cannot_form_a_matched_pair():
    sources, begin, end, fields, masks, scales = _train_fixture()
    site = np.flatnonzero(fields[1, :, 4])[0]
    masks[2, site, 1] = False
    choices, summary = build_pairs(sources, begin, end, fields, masks, scales)
    assert summary["selected_contrast_rows"] == 0
    assert summary["hold_only_sources_with_level_labels"] == 1
    assert choices[0][:, :2].tolist() == [[0, 1]]
    assert choices[2].shape == (0, 130)

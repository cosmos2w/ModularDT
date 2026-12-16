from types import SimpleNamespace

import numpy as np
import pytest
import torch
from channelthermal.inverse.transport_reader import _AppliedReadCapture, _member_identity
from channelthermal.native_design import build_native_design, build_native_field_inputs


def test_compact_prescribed_inputs_match_dense_design_with_padding_and_motion():
    config = {
        "domain": {"nx": 12, "ny": 6, "lx": 12.0, "ly": 6.0, "module_radius": 0.5},
        "layout": {"num_modules": 2, "centers": [[3.0, 2.5], [7.0, 2.5]], "heat_powers": [0.77, 1.40]},
        "flow": {"re": 80.0, "u_in": 1.2},
        "thermal": {
            "solid_alpha": 0.01,
            "fluid_alpha": 0.02,
            "solid_k": 1.0,
            "fluid_k": 2.0,
            "t_in": 0.0,
            "t_wall": 0.0,
        },
        "local_module": {"n_interface_points": 64, "local_grid_size": 4},
    }
    dense = build_native_design(config, "fixture", member_ids=("first", "second"))
    public_cells = [25, 26, 27, 30, 31]
    positions = dense.fluid_xy_source[public_cells]
    compact, heat, fluid = build_native_field_inputs(config, positions, slots=4)

    for key, tensor in dense.structure.items():
        value = compact[key]
        if key in ("module_centers", "module_present", "raster_module_centers", "raster_heat_powers"):
            assert not value[2:].any()
            value = value[:2]
        np.testing.assert_array_equal(value, tensor.numpy()[0])
        assert value.dtype == tensor.numpy().dtype
    np.testing.assert_array_equal(heat[:2], dense.heat.numpy()[0])
    np.testing.assert_array_equal(fluid, dense.fluid_valid[public_cells])
    assert not fluid[1] and not fluid[2]  # Both grid centres touch a disk boundary.

    config["layout"]["centers"] = [[3.2, 2.5], [7.0, 2.5]]
    config["layout"]["heat_powers"] = [0.86, 1.31]
    edited, edited_heat, edited_fluid = build_native_field_inputs(config, positions, slots=4)
    assert edited_fluid[1] and not edited_fluid[2]
    assert not np.array_equal(compact["raster_module_centers"], edited["raster_module_centers"])
    assert not np.array_equal(heat, edited_heat)


def test_batched_capture_aligns_tiles_padding_and_physical_interpolation():
    # Two retained grid cells in different tiles, with the first cell reused
    # by a second observation. IDs on padded tile rows must contribute nothing.
    capture = _AppliedReadCapture(
        (
            torch.tensor([-1, 0, -1, 1]),
            torch.tensor([[1.0, 0.0], [3.0, 0.0]]),
            torch.tensor([[0, 1], [0, 0]]),
            torch.tensor([[0.25, 0.75], [1.0, 0.0]]),
        )
    )
    sources = torch.tensor([[10, 30], [90, -1]])
    scene = SimpleNamespace(
        num_modules=2,
        num_environment_tokens=1,
        module_ids=sources,
        environment_ids=torch.tensor([[5], [5]]),
    )
    prepared = SimpleNamespace(scene=scene)

    def visit(cells, active, keys, coefficients):
        query_ids = torch.tensor(cells)
        query = SimpleNamespace(
            batch_size=2,
            num_queries=2,
            query_ids=query_ids,
            query_mask=torch.tensor(active, dtype=torch.bool),
            coordinates=torch.stack((query_ids, torch.zeros_like(query_ids)), dim=-1).float(),
        )
        capture(prepared, query, torch.tensor(keys), torch.tensor(coefficients))

    visit([[0, 1], [1, 1]], [[True, True], [True, False]], [0, 3, 4, 5, 6, 8], [0.1, 0.2, 0.4, 0.2, 0.5, 0.2])
    visit([[3, 1], [2, 3]], [[True, False], [True, True]], [0, 1, 2, 9, 11], [0.4, 0.2, 0.6, 0.25, 0.4])
    module, environment, environment_ids = capture.readout(sources)
    np.testing.assert_allclose(module, [[[0.35, 0.25], [0.20, 0.40]], [[0.3125, 0.0], [0.5, 0.0]]])
    np.testing.assert_allclose(environment, [[[0.50], [0.20]], [[0.35], [0.20]]])
    np.testing.assert_array_equal(environment_ids, [[5], [5]])
    with pytest.raises(ValueError, match="different original member columns"):
        capture.readout(sources.flip(-1))


def test_original_member_labels_stay_aligned_under_permutation():
    original, ids = _member_identity(("disk-2", "disk-1"), 2)
    permuted, permuted_ids = _member_identity(original[::-1], 2)
    assert permuted == original[::-1]
    np.testing.assert_array_equal(permuted_ids, ids[::-1])
    original, ids = _member_identity(np.array([9, 3]), 2)
    assert original == (9, 3)
    np.testing.assert_array_equal(ids, original)

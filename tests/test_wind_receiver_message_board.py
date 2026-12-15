"""Wind design-board geometry, raw policy, and the public proposal path."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from honf_forward_core.content_hypergraph import ContentHypergraphCoreV2
from honf_forward_core.models import relation_anchored_config
from tools.wind_receiver_message_board import (
    _native, _preview, _proposal_baseline, board_requests, choose_final, feasible,
    field_summary, geometry_distance, proposal_finalist, quadrature,
)
from windfarm.normalization import VelocityNormalizer, VerticalProfileBaseline
from windfarm.relation_anchored import WindRelationAnchoredAdapter
from tools import wind_receiver_message_board as board


DEFINITION = {"validation_population_size": 12, "reference_speed_mps": 9., "rotor_diameter_m": 80.,
              "hub_height_m": 70., "rectangle_m": {"x": [0., 4.], "y": [-4., 4.]},
              "core_half_width_m": 2., "primary_spacing_m": 1., "sensitivity_spacing_m": 2.,
              "directions_deg": [270., 300.],
              "families": [{"turbine_count": 9, "layout_ids": [40, 168]},
                           {"turbine_count": 19, "layout_ids": [69, 122, 140]}]}


def test_quadrature_combined_guard_and_deterministic_fallback():
    coordinates, masks = quadrature(1, DEFINITION)
    assert coordinates.shape == (32, 3)
    assert masks["core"].sum() == masks["outer"].sum() == 16
    assert masks["outer_left"].sum() == masks["outer_right"].sum() == 8
    assert quadrature(2, DEFINITION)[0].shape == (8, 3)
    baseline_field = np.zeros((len(coordinates), 3))
    changed = baseline_field.copy()
    changed[masks["core"], 0] = 1
    changed[masks["outer_left"], 0] = -1
    changed[masks["outer_right"], 0] = 2
    baseline, result = field_summary(baseline_field, masks), field_summary(changed, masks)
    assert result["outer_left_ux_mps"] < 0 and feasible(result, baseline)
    assert choose_final(1, baseline, 2, result) == 2
    failed = {"core_ux_mps": 2., "outer_ux_mps": -1.}
    assert choose_final(1, baseline, 2, failed) == 1
    assert proposal_finalist(baseline, {8: failed, 7: failed}) == (7, False)
    assert proposal_finalist(baseline, {8: result, 7: failed}) == (8, True)
    with pytest.raises(ValueError, match="finite"):
        field_summary(np.full((32, 3), np.nan), masks)


def test_input_only_family_selection_and_assignment_distance():
    rows = [(family["turbine_count"], layout, direction) for family in DEFINITION["families"]
            for direction in DEFINITION["directions_deg"] for layout in family["layout_ids"]]
    rows += [(99, 1000 + index, 270.) for index in range(12 - len(rows))]
    metadata = {"n_turbines": np.array([row[0] for row in rows]),
                "layout_index": np.array([row[1] for row in rows]),
                "wd_deg": np.array([row[2] for row in rows])}
    provider = SimpleNamespace(view=SimpleNamespace(metadata=metadata), validation_rows=np.arange(12))
    selected = board_requests(provider, DEFINITION)
    assert len(selected) == 4 and sum(len(row["rows"]) for row in selected) == 10
    assert sum(len(row["rows"]) == 3 for row in selected) == 2
    assert all(row["baseline_row"] == min(row["rows"]) for row in selected)
    first = SimpleNamespace(module_centers=np.array([[0., 0., 1.], [2., 0., 1.]]), module_present=np.ones(2))
    shuffled = SimpleNamespace(module_centers=np.array([[2., 0., 1.], [0., 0., 1.]]), module_present=np.ones(2))
    shifted = SimpleNamespace(module_centers=np.array([[3., 0., 1.], [1., 0., 1.]]), module_present=np.ones(2))
    assert geometry_distance(first, shuffled) == 0
    assert geometry_distance(first, shifted) == 1


def test_real_wind_adapter_message_only_and_zero_edit_on_identical_probes(monkeypatch):
    normalizer = VelocityNormalizer(mean=np.zeros(3), std=np.ones(3), safe_std=np.ones(3), u_ref_mps=9.)
    profile = VerticalProfileBaseline(np.array([0., 2.]), np.array([[5., 0., 0.], [7., 0., 0.]]), np.array([2, 2]))
    base = ContentHypergraphCoreV2(module_input_dim=2, environment_input_dim=7, coordinate_dim=3,
        query_input_dim=7, operating_input_dim=11, output_dim=3, architecture="A2-D", context_dim=8,
        num_heads=2, context_depth=2, local_hidden_dim=8, dropout=0., init_seed=17).get_config()
    config = relation_anchored_config("relation_anchored", base, input_dataset="wind", query_tile_size=8,
                                      message_reuse="receiver_specific")
    model = WindRelationAnchoredAdapter(normalizer, profile, core_config=config, environment_shape=(2, 2, 2)).double().eval()
    def case(row, centers):
        return SimpleNamespace(index=row, case="fixture", layout_index=row, wind_direction_deg=270.,
            module_centers=np.asarray(centers), module_features=np.array([[.5, .8], [.5, .8]]),
            module_present=np.ones(2), global_context=np.zeros(11), diameter_m=80., hub_height_m=70., n_turbines=2,
            support=SimpleNamespace(lower_D=np.zeros(3), extent_D=np.array([2., 2., 2.])),
            geometry_for_queries=lambda values: values)
    baseline = case(1, [[.2, .3, .8], [1.2, 1., .8]])
    candidate = case(2, [[.3, .4, .8], [1.3, 1.1, .8]])
    positions = np.array([[48., 56., 72.], [112., 96., 88.]])
    native_decode = model.core.decode
    calls = []
    def capture_decode(*args, **kwargs):
        calls.append(kwargs)
        return native_decode(*args, **kwargs)
    monkeypatch.setattr(model.core, "decode", capture_decode)
    with torch.no_grad():
        full_base = _native(model, baseline, positions)
        base_inputs, base_velocity, base_cost, base_parity = _proposal_baseline(model, baseline, positions, full_base)
        zero_edit = _preview(model, baseline, positions, base_inputs)
        preview = _preview(model, candidate, positions, base_inputs)
        full_candidate = _native(model, candidate, positions)
        candidate_inputs, _, _, _ = _proposal_baseline(model, candidate, positions, full_candidate)
    assert len(calls) == 2 and all(call["intervention"] == {"read_mode": "full"} for call in calls)
    assert full_base["cost"]["execution"] == "ordinary full core.decode"
    assert base_cost["total_s"] >= 0 and base_parity["physical_max_abs_mps"] < 1e-12
    assert base_parity["zero_edit_physical_max_abs_mps"] < 1e-12
    assert base_cost["execution"] == "single full head-input read and joint-head evaluation"
    assert base_cost["joint_head_query_rows"] == len(positions)
    np.testing.assert_allclose(base_velocity, full_base["velocity"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(zero_edit["velocity"], full_base["velocity"], atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(preview["message"], candidate_inputs.receiver_message, atol=1e-12, rtol=1e-12)
    assert preview["cost"]["read_work"].get("query_unique_union_raw_score_pairs_E", 0) == 0
    assert preview["cost"]["read_work"].get("query_E_member_query_affine_rows", 0) == 0
    assert full_candidate["cost"]["read_work"]["query_unique_union_raw_score_pairs_E"] > 0


def test_lock_precedes_truth_join_and_scoring_uses_the_locked_choice(tmp_path, monkeypatch):
    requests = [{"request_id": "n9_wd270", "family_count": 9, "direction_deg": 270.,
                 "rows": [1, 2, 3], "baseline_row": 1}]
    lock_path = tmp_path / "locked.json"
    score_path = tmp_path / "scored.json"
    checkpoint_path = tmp_path / "epoch_1000.pt"
    calls = {"reference_reads": 0, "full_replays": [], "proposal_baselines": []}
    metadata = {}
    cases = {}
    for row in (1, 2, 3):
        centers = np.column_stack((np.arange(9) + .1 * row, np.zeros(9), np.ones(9) * .875))
        cases[row] = SimpleNamespace(index=row, n_turbines=9, wind_direction_deg=270., diameter_m=80.,
            hub_height_m=70., module_centers=centers, module_present=np.ones(9),
            geometry_for_queries=lambda values: values)
    class Volume:
        def run(self, row):
            assert lock_path.is_file(), "physical reference read occurred before the prediction lock"
            calls["reference_reads"] += 1
            return SimpleNamespace(index=row)
    view = SimpleNamespace(reference_speed_mps=9., metadata=metadata, volume=Volume(), run=lambda row: cases[row])
    provider = SimpleNamespace(view=view)
    class Core:
        message_reuse = "receiver_specific"
        def decode_message_only(self, prepared, query, read_mode):
            return SimpleNamespace(message=torch.tensor([float(prepared.row)]))
    class Model:
        core = Core()
        def eval(self):
            return self
        def parameters(self):
            return iter((torch.zeros(1),))
    monkeypatch.setattr(board, "_new_output", lambda output: (output, output.with_suffix(".npz"), {}))
    monkeypatch.setattr(board, "board_requests", lambda provider, definition: requests)
    monkeypatch.setattr(board, "restore_model", lambda *args, **kwargs:
                        (Model(), provider, {"epoch": 1000}, checkpoint_path))
    def array(positions, core, outer):
        values = np.zeros((len(positions), 3), dtype=np.float64)
        values[np.abs(positions[:, 1]) < 2, 0] = core
        values[np.abs(positions[:, 1]) >= 2, 0] = outer
        return values
    full = {1: (3., 3.), 2: (5., 3.1), 3: (6., 2.8)}
    proposals = {2: (10., 2.5), 3: (8., 3.2)}
    physical = {1: (3., 3.), 2: (4., 3.2), 3: (9., 2.9)}
    def native(model, case, positions):
        calls["full_replays"].append(case.index)
        return {"velocity": array(positions, *full[case.index]), "prepared": SimpleNamespace(row=case.index),
                "query": object(), "cost": {"total_s": 1., "execution": "ordinary full core.decode"}}
    def proposal_baseline(model, case, positions, ordinary_baseline):
        calls["proposal_baselines"].append(case.index)
        assert "prepared" not in ordinary_baseline and "query" not in ordinary_baseline
        return (SimpleNamespace(receiver_message=torch.tensor([float(case.index)])),
                array(positions, *full[case.index]), {"total_s": 1.4}, {})
    def preview(model, case, positions, baseline_inputs):
        return {"velocity": array(positions, *proposals[case.index]),
                "message": torch.tensor([float(case.index)]), "cost": {"total_s": .2}}
    def reference(run, positions):
        return None, None, array(positions, *physical[run.index])
    monkeypatch.setattr(board, "_native", native)
    monkeypatch.setattr(board, "_proposal_baseline", proposal_baseline)
    monkeypatch.setattr(board, "_preview", preview)
    monkeypatch.setattr(board, "_native_stencils", reference)
    locked = board.lock({"dataset": "wind"}, tmp_path, "latest", definition=DEFINITION,
                        device="cpu", weights="raw", output=lock_path)
    assert calls["reference_reads"] == 0
    assert sorted(calls["full_replays"]) == [1, 2, 3]
    assert calls["proposal_baselines"] == [1]
    policies = locked["requests"][0]["policies"]
    assert (policies["reused_message"]["finalist_row"], policies["reused_message"]["locked_row"]) == (3, 1)
    assert (policies["input_geometry"]["finalist_row"], policies["input_geometry"]["locked_row"]) == (2, 2)
    assert policies["direct"]["locked_row"] == 2
    assert policies["reused_message"]["charged_seconds"] == pytest.approx(1.4 + .2 + .2 + 1.)
    assert policies["direct"]["charged_seconds"] == pytest.approx(3.)
    assert locked["requests"][0]["baseline_proposal_cost"]["total_s"] == 1.4
    assert locked["requests"][0]["baseline_proposal"] == locked["requests"][0]["baseline"]
    scored = board.score({"dataset": "wind"}, tmp_path, "latest", device="cpu", weights="raw",
                         lock_path=lock_path, output=score_path)
    assert calls["reference_reads"] == 3
    request = scored["requests"][0]
    assert request["oracle_row"] == 2
    assert request["policies"]["reused_message"]["complete_pool_regret_mps"] == 1.
    assert request["policies"]["input_geometry"]["complete_pool_regret_mps"] == 0.
    assert request["rows_scored"]["3"]["proposal_false_feasible"]
    assert request["rows_scored"]["2"]["proposal_false_infeasible"]
    board.lock({"dataset": "wind"}, tmp_path, "latest", definition=DEFINITION,
               device="cpu", weights="raw", output=tmp_path / "direct_locked.json", direct_only=True)
    assert calls["proposal_baselines"] == [1]

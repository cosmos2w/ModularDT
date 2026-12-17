import numpy as np
import torch
from channelthermal.inverse.redesign_train_inputs import _exact_hits, _interval_cost

from honf_inverse_core.assembly.redesign_network import RedesignResponse, decode_operations
from honf_inverse_core.assembly.redesign_objective import CONFIGURATIONS, expected_regret
from honf_inverse_core.assembly.redesign_recording import metric_weights, recording_definitions


def _example():
    generator = torch.Generator().manual_seed(31)

    def draw(*shape):
        return torch.rand(shape, generator=generator)

    valid = torch.ones(2, 4, 2, dtype=torch.bool)
    valid[:, 3] = False
    return {
        "members": draw(2, 3, 5), "active": torch.ones(2, 3, dtype=torch.bool),
        "free": torch.ones(2, 3, 2, dtype=torch.bool), "positions": draw(2, 4, 2),
        "values": draw(2, 4, 2), "valid": valid, "context": torch.tensor([[True, True, False, True]] * 2),
        "relative": draw(2, 4, 3, 2), "mass": torch.ones(2, 4, 3), "shares": draw(2, 4, 3).softmax(-1),
        "shift_index": torch.tensor([[2, 0, 1]] * 2), "shuffle_index": torch.tensor([[1, 0, 2]] * 2),
    }, draw(2, 5, 3, 2) * 0.12


def _network(treatment="Aligned", **options):
    return RedesignResponse(treatment, member_dim=5, spatial_dim=2, channels=2, axes=2, width=16,
                            heads=2, operations=2, **options)


def test_pair_expansion_matches_direct_member_products_and_hold():
    state, motion = _example()
    model = _network(offset=True, change_bias=True)
    motion[:, 0] = 0
    motion[:, 1, 1:] = 0
    features = model.encode_state(state)
    predicted = model.predict(features, motion)
    diagonal = model.predict(features._replace(pair_weights=torch.zeros_like(features.pair_weights),
                                                same_member=torch.zeros_like(features.same_member)), motion)
    projections = torch.einsum("bqfmrx,bamx->baqfmr", features.factors, motion)
    direct = sum((projections[..., i, :] * projections[..., j, :] * features.pair_weights[:, None]).sum(-1)
                 for i, j in ((0, 1), (0, 2), (1, 2)))
    torch.testing.assert_close(predicted["field_change"], diagonal["field_change"] + direct)
    torch.testing.assert_close(predicted["field_change"][:, :2], diagonal["field_change"][:, :2], rtol=0, atol=0)
    assert predicted["field_change"][:, 0].count_nonzero() == predicted["change_bias"][:, 0].count_nonzero() == 0
    assert predicted["field_change"][:, :, 3].count_nonzero() == 0


def test_aligned_reindexing_interventions_and_public_context():
    state, motion = _example()
    model = _network()
    actual = model.predict(model.encode_state(state), motion)["field_change"]
    perm = torch.tensor([2, 1, 0])
    reordered = {**state, **{key: state[key][:, perm] for key in ("members", "active", "free")},
                 "relative": state["relative"][:, :, perm], "shares": state["shares"][:, :, perm]}
    torch.testing.assert_close(model.predict(model.encode_state(reordered), motion[:, :, perm])["field_change"], actual)
    for intervention in ("cyclic", "masked"):
        moved = model.predict(model.encode_state(state, intervention), motion)["field_change"]
        assert (moved - actual).abs().max() > 1e-6
    changed = {**state, "values": state["values"].clone(), "bounds": torch.randn(2, 3, 2, 2)}
    changed["values"][:, 2] += 100
    torch.testing.assert_close(model.predict(model.encode_state(changed), motion)["field_change"], actual)
    mass_model = _network("Mass")
    for intervention in ("cyclic", "masked"):
        torch.testing.assert_close(mass_model.predict(mass_model.encode_state(state, intervention), motion)["field_change"],
                                   mass_model.predict(mass_model.encode_state(state), motion)["field_change"])


def test_shared_initialization_decision_ramp_and_measured_regret():
    assert len(CONFIGURATIONS) == 14
    offset = _network("Fields", offset=True, rank=0)
    successor = _network("Aligned", offset=True, change_bias=True, successor=True)
    common, extended = offset.state_dict(), successor.state_dict()
    assert all(torch.equal(value, extended[key]) for key, value in common.items())
    definitions = recording_definitions(CONFIGURATIONS["Redesign_Physical_Fields"], technical=False)
    assert metric_weights(definitions, 100)["choice_regret"] == 0
    assert metric_weights(definitions, 200)["choice_regret"] == 0.25
    assert metric_weights(definitions, 300)["choice_regret"] == 0.5
    scores = torch.tensor([[[0.2], [0.2], [0.0]]], requires_grad=True)
    measured = torch.tensor([[[0.0], [0.2], [0.3]]])
    regret = expected_regret(scores, measured, torch.tensor([[[True], [True], [False]]]))
    torch.testing.assert_close(regret, torch.tensor([[0.1]]))
    regret.sum().backward()
    assert scores.grad[0, 0, 0] > 0 and scores.grad[0, 1, 0] < 0 and scores.grad[0, 2, 0] == 0
    assert expected_regret(scores, measured, torch.zeros_like(measured, dtype=torch.bool)).item() == 0


def test_operation_decoding_and_successor_conditioning():
    state, motion = _example()
    model = _network(successor=True)
    features = model.encode_state(state)
    rows = torch.zeros(2, 4, 2)
    rows[0, [0, 1], 0] = torch.tensor([1.0, -1.0])
    rows[1, [2, 3], 1] = torch.tensor([1.0, -1.0])
    field_change = model.predict(features, motion)["field_change"]
    operation = decode_operations(field_change, rows)
    torch.testing.assert_close(operation[..., 0], field_change[..., 0, 0] - field_change[..., 1, 0])
    torch.testing.assert_close(operation, decode_operations(field_change, rows[None].expand(2, -1, -1, -1)))
    valid = torch.ones(2, 5, 3, 2, dtype=torch.bool)
    bounds = torch.tensor([-0.1, float("inf")]).expand(2, 3, 2, 2)
    values = model.successor_cost(features, torch.zeros(2, 2), operation, bounds, valid, motion,
                                 torch.zeros(2, 5), torch.ones(2, 2), torch.ones(2))
    assert values.shape == (2, 5, 3) and values.isfinite().all()
    torch.testing.assert_close(values[..., 0], values[..., 1])


def test_batched_menu_keeps_ordered_terms_and_open_bound_failures():
    observations = np.array([[[1.0, 2.0], [1.1, 1.8]], [[2.0, 3.0], [1.8, 3.1]]])
    bounds = np.array([[[[1.0, 2.0], [1.0, 2.0]]], [[[1.0, 2.0], [3.0, 3.2]]]])
    required = np.ones((2, 1, 2), dtype=bool)
    closure = np.ones_like(bounds, dtype=bool)
    closure[0, 0, 0, 0] = False
    valid = np.ones_like(observations, dtype=bool)
    valid[1, 1, 0] = False
    distance, supported = _interval_cost(observations, valid, bounds, required)
    np.testing.assert_array_equal(distance, 0.0)
    np.testing.assert_array_equal(supported[..., 0], [[True, True], [True, False]])
    passes = _exact_hits(observations, bounds, required, closure, supported)
    np.testing.assert_array_equal(passes[..., 0], [[False, True], [True, False]])

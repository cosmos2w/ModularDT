"""Qualify Thermal action supervision and public decoding on a CPU fixture."""

import gzip
import json

import numpy as np
import torch
from channelthermal.inverse.action_data import _held_visited, _observation
from channelthermal.inverse.action_model import ActionModel, build_head, prepare_action_data
from channelthermal.inverse.assembly_bank import FIELD_CHANNELS
from channelthermal.inverse.local_assembly import (
    QUERY_IDS,
    ThermalLocalCompiler,
    ThermalLocalRequest,
    ThermalLocalScales,
    ThermalSupport,
    ThermalTerm,
)
from channelthermal.inverse.response_inputs import DIMENSIONS
from channelthermal.inverse.response_model import ResponseModel
from channelthermal.inverse.rollout_train import inherit_response, response_definitions
from channelthermal.inverse.transport_geometry import MEMBER_RANGE, TransportGeometry
from channelthermal.inverse.transport_observations import ThermalObservations

from honf_inverse_core.assembly.action_network import PROPOSER_CONFIGURATIONS, SCORER_CONFIGURATIONS
from honf_inverse_core.assembly.action_objective import action_losses
from honf_inverse_core.assembly.response_network import SignedResponse
from honf_inverse_core.assembly.rollout_fit import action_definitions, action_epoch


class FixtureCompiler(ThermalLocalCompiler):
    def __init__(self):
        self.positions = np.column_stack((np.linspace(0.25, 11.75, 32), np.full(32, 3.5)))
        self.query_ids = QUERY_IDS
        self.scales = ThermalLocalScales((0.0,) * 5, (1.0,) * 5)
        supports = (ThermalSupport("point", query) for query in self.query_ids)
        self._support_data = {support: self._make_support(support) for support in supports}


def _fields(pressure, temperature):
    fields = np.zeros((32, len(FIELD_CHANNELS)))
    fields[0, FIELD_CHANNELS.index("p")] = pressure
    fields[1, FIELD_CHANNELS.index("temperature")] = temperature
    return fields.tolist()


def _fixture():
    compiler = FixtureCompiler()
    normalization = {
        "physical": {"field_mean": (0.0,) * 5, "field_std": (1.0,) * 5},
        "demand": {"point_iqr": np.ones((32, 5)), "difference_iqr": np.ones((32, 32, 5))},
    }
    parent = ResponseModel(
        SignedResponse("Field_Response", **DIMENSIONS).eval(),
        ThermalObservations(compiler, normalization),
        normalization,
        epoch=1000,
        seed=0,
    )
    request = ThermalLocalRequest(
        2,
        90.0,
        (
            ThermalTerm("point", "p", (ThermalSupport("point", QUERY_IDS[0]),), lower=1.0, lower_closed=False),
            ThermalTerm("point", "temperature", (ThermalSupport("point", QUERY_IDS[1]),), lower=1.0),
        ),
    )
    members = np.array([[2.0, 2.0, 1.25], [8.0, 4.0, 1.25]])
    valid = np.ones((32, 5), dtype=bool).tolist()
    menu = {
        "base_id": "protected_root",
        "menu_id": "source_root",
        "depth": 0,
        "response_group": "root",
        "requests": {"joint_goal": request.to_record()},
        "re": request.re,
        "member_ids": ["west", "east"],
        "free": [[False, True, True], [True, True, True]],
        "state": {"members": members.tolist(), "fields": _fields(0.0, 0.0), "valid": valid},
    }

    def candidate(index, pressure, temperature, *, verified=True, witness=None):
        updated = members.copy()
        updated[1, 0] += index * 0.01
        return {
            "kind": "archived_move",
            "family": "hold" if index == 0 else "position",
            "members": updated.tolist(),
            "fields": _fields(pressure, temperature),
            "valid": valid,
            "native_verified": verified,
            "radius": 0.03,
            "continuation": {"joint_goal": witness} if witness is not None else {},
            "validation": False,
        }

    menu["candidates"] = [
        candidate(0, 0.0, 0.0),
        candidate(1, 1.2, 1.3),
        candidate(2, 1.0, 1.1),
        candidate(3, 0.15, 0.15),
        candidate(4, 0.0, 1.0),
        candidate(5, 1.1, 1.1, verified=False),
        candidate(6, 0.0, -0.2, witness={"hit": True, "remaining": 3}),
        candidate(7, -0.1, 0.0, witness={"hit": False, "remaining": None}),
        {
            "kind": "failed",
            "family": "position",
            "status": "geometry_failed",
            "members": None,
            "proposed_members": [[2.0, 2.0, 1.25], [-0.1, 4.0, 1.25]],
            "native_verified": False,
            "radius": 0.03,
        },
    ]
    return parent, menu, request


def test_action_pack_exact_joint_ranking_and_observed_trajectory_masks(tmp_path):
    parent, root, _ = _fixture()
    visited = dict(root, response_group=None, depth=2)
    for index in range(100):
        visited["menu_id"] = f"visited_state_{index}"
        if _held_visited(visited):
            break
    assert _held_visited(visited)
    path = tmp_path / "menus.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for menu in (root, visited):
            stream.write(json.dumps(menu) + "\n")
    train, held, receipt = prepare_action_data(parent, path, "cpu")
    assert receipt["encoded_menus"] == 2
    assert receipt["whole_visited_holdout"]["menu_ids"] == [visited["menu_id"]]
    assert receipt["row_counts"] == {"train": 1, "validation": 1}
    assert receipt["coverage"]["validation"]["continuation_useful"] == 2
    assert not train["encoded_members"].is_inference() and not train["encoded_members"].requires_grad

    ranks = train["interval_order"][0]
    gains = train["immediate_gain"][0]
    assert ranks[1] < ranks[2]  # The second move hits a strict boundary and misses.
    assert gains[1] == gains[2]
    assert ranks[3] < ranks[4] and gains[3] < gains[4]  # Joint worst violation takes precedence.
    assert ranks[5] < 0 and train["immediate_known"][0, 5]
    assert not train["continuation_utility_known"][0, 5]
    assert train["continuation_flow_weight"][0, 6] == 0.25
    assert not train["immediate_useful"][0, 6]
    assert train["continuation_utility_known"][0, 0] and not train["continuation_useful"][0, 0]
    assert train["continuation_utility_known"][0, 8] and not train["immediate_known"][0, 8]

    for configurations in (SCORER_CONFIGURATIONS, PROPOSER_CONFIGURATIONS):
        heads = [build_head(name, 3, "cpu") for name in configurations]
        for first, second in zip(heads[0].state_dict().values(), heads[1].state_dict().values(), strict=True):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        for name, head in zip(configurations, heads, strict=True):
            training = action_losses(head, train, name)
            training["total"].backward()
            assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in head.parameters())
            assert torch.isfinite(training["total"])
            head.eval()
            torch.testing.assert_close(action_losses(head, held, name), action_losses(head, held, name), rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in parent.network.parameters())


def test_public_action_model_samples_reproducible_distinct_legal_motions():
    parent, menu, request = _fixture()
    observation, free = _observation(menu, parent.observations)
    geometry = TransportGeometry.from_request(
        parent.observations.compiler, request, member_ids=observation.member_ids, free=free
    )
    model = ActionModel(parent, build_head(PROPOSER_CONFIGURATIONS[0], 7, "cpu").eval())
    encoded = model.encode(observation, geometry)
    options = {"radius": 0.03, "count": 4, "seed": 117}
    layouts = model.propose(encoded, geometry, observation.members, **options)
    np.testing.assert_array_equal(layouts, model.propose(encoded, geometry, observation.members, **options))
    assert len(layouts) == 4
    assert len({layout.tobytes() for layout in layouts}) > 1
    assert all(not geometry.check(layout)[1] for layout in layouts)
    motion = (layouts - observation.members) / MEMBER_RANGE
    assert np.abs(motion).max() <= options["radius"] + 1e-12
    assert not motion[:, ~free].any()
    exchange = model.propose(encoded, geometry, observation.members, **options, exchange=True)
    np.testing.assert_allclose(exchange[..., :2], np.broadcast_to(observation.members[:, :2], exchange[..., :2].shape))
    np.testing.assert_allclose(exchange[..., 2].sum(-1), observation.members[:, 2].sum(), atol=1e-12)

    scorer = ActionModel(parent, build_head(SCORER_CONFIGURATIONS[0], 7, "cpu").eval())
    context = scorer.encode(observation, geometry)
    scores = scorer.score(context, motion)
    assert scores.shape == (4,) and np.isfinite(scores).all()
    np.testing.assert_allclose(scorer.score(context, motion[::-1]), scores[::-1], atol=1e-7)


def test_zero_finite_start_inherits_the_complete_parent_map():
    parent, menu, request = _fixture()
    parent.normalization["network"] = {**DIMENSIONS, "treatment": "Field_Response", "quadratic": False}
    child, normalization = inherit_response(parent, True)
    finite = ResponseModel(child.eval(), parent.observations, normalization, 0, 0)
    assert not parent.network.quadratic and not parent.normalization["network"]["quadratic"]
    observation, free = _observation(menu, parent.observations)
    coefficients = finite.predict(observation, request.re, free)
    np.testing.assert_allclose(coefficients[:1], parent.predict(observation, request.re, free), rtol=1e-5, atol=1e-7)
    assert not coefficients[1].any()
    assert child.properties.weight.data_ptr() != parent.network.properties.weight.data_ptr()
    defs = response_definitions()
    assert "factual" in defs["training_columns"][2]["meaning"]
    assert "FIT root" in defs["validation_columns"][2]["meaning"]


def test_action_epoch_uses_each_terms_own_eligible_count():
    # No ranking labels for the second minibatch. Its zero contribution cannot
    # dilute the first minibatch's only known comparison.
    def measured(model, batch):
        x = batch["labels"]
        count = (x > 0).sum()
        return {
            "immediate_gain": x.mean(),
            "immediate_gain_examples": torch.tensor(len(x)),
            "pairwise_rank": x.sum() / count.clamp_min(1),
            "pairwise_rank_examples": count,
        }

    row = action_epoch(
        torch.nn.Linear(1, 1),
        measured,
        {"labels": torch.tensor([0.0, 3.0, 0.0])},
        3,
        batch_size=2,
        definitions=action_definitions("Action_Interval_Ranker"),
    )
    assert row["total"] == 4 and row["immediate_gain"] == 1 and row["pairwise_rank"] == 3
    assert row["examples"] == 3 and row["pairwise_rank_examples"] == 1

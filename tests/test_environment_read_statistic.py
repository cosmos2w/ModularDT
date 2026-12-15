"""The opt-in E statistic uses live priors without changing member execution."""
import copy
from dataclasses import fields, replace

import pytest
import torch

from honf_forward_core.interaction_reused_member_routing import (
    AnchoredMemberRoutingCore, DetailAnchoredMemberRoutingCore,
    HyperedgeNonlinearReadCore, anchored_core_from_config, anchored_row_read,
)
from honf_forward_core.interaction_reused_member_routing.anchored import _agreement_from_kl
from honf_forward_core.models import build_model, relation_anchored_config
from tests.anchored_fixtures import _base_config
from tests.test_e_anchored_packed_execution import fixture


AGREEMENT = "access_prior_agreement"
ENTROPY = "count_normalized_entropy"


def _row(scores, prior, *, values=None, candidate=None, query_mask=None, calibration="inherited"):
    queries, members = scores.shape
    gate = torch.nn.Linear(4, 2, bias=False).to(scores)
    with torch.no_grad():
        gate.weight.copy_(scores.new_tensor([[.1, -.2, .3, .4], [-.2, .1, -.4, -.3]]))
    return anchored_row_read(
        scores, prior,
        torch.ones(members, dtype=torch.bool) if candidate is None else candidate,
        scores.new_tensor([[.2, -.7]]).expand(members, -1) if values is None else values,
        scores.new_tensor([[.4, -.3]]).expand(queries, -1), gate, members,
        torch.ones(queries, dtype=torch.bool) if query_mask is None else query_mask,
        score_calibration=calibration, read_statistic=AGREEMENT,
    )


@pytest.mark.parametrize("calibration", ["inherited", "bounded_tanh"])
def test_direct_statistic_matches_float64_kl_and_live_prior_gradient(calibration):
    scores = torch.tensor([[.7, -1.1, 2.4], [.1, .9, -.3]], dtype=torch.double, requires_grad=True)
    prior = torch.tensor([.07, .4, .8], dtype=torch.double, requires_grad=True)
    result = _row(scores, prior, calibration=calibration)
    conditional = prior / prior.sum()
    expected = (-(result.probabilities * (result.probabilities.log() - conditional.log())).sum(-1)).exp()
    torch.testing.assert_close(result.access_prior_agreement, expected, rtol=1e-13, atol=1e-14)
    gradients = torch.autograd.grad(result.access_prior_agreement.sum(), (prior, scores))
    assert all(torch.isfinite(value).all() and value.abs().sum() > 0 for value in gradients)


@pytest.mark.parametrize("calibration", ["inherited", "bounded_tanh"])
def test_fixed_read_subdivision_preserves_values_strength_and_tied_gradients(calibration):
    prior = torch.tensor([.9, .1], dtype=torch.double, requires_grad=True)
    scores = torch.tensor([[1.3, -.8]], dtype=torch.double, requires_grad=True)
    values = torch.tensor([[.5, -.2], [1.1, .7]], dtype=torch.double, requires_grad=True)
    original = _row(scores, prior, values=values, calibration=calibration)
    mapping = torch.tensor([0, 0, 1])
    split = _row(scores[:, mapping], prior[mapping] * prior.new_tensor([.3, .7, 1.]),
                 values=values[mapping], calibration=calibration)
    for name in ("access_prior_agreement", "expectation", "strength", "context_before_strength", "context"):
        torch.testing.assert_close(getattr(split, name), getattr(original, name), rtol=1e-13, atol=1e-14)
    assert not torch.allclose(original.normalized_entropy, split.normalized_entropy)
    # Copies are tied to their original variables. Autograd sums all copy
    # contributions, which is the derivative of the same physical input.
    def objective(result):
        return result.context.square().sum() + .2 * result.access_prior_agreement.sum()
    expected = torch.autograd.grad(objective(original), (prior, scores, values), retain_graph=True)
    actual = torch.autograd.grad(objective(split), (prior, scores, values))
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, rtol=1e-12, atol=1e-13)


def test_agreement_singleton_padding_empty_masked_queries_and_equal_scores():
    prior = torch.tensor([.9, .1, 0.], dtype=torch.double)
    scores = torch.tensor([[2., 2., -900.], [2., 2., 500.]], dtype=torch.double)
    result = _row(scores, prior, query_mask=torch.tensor([True, False]))
    torch.testing.assert_close(result.access_prior_agreement, torch.tensor([1., 0.], dtype=torch.double))
    assert result.probabilities[:, 2].count_nonzero() == 0
    assert result.context[1].count_nonzero() == result.strength[1].count_nonzero() == 0
    singleton = _row(scores, prior, candidate=torch.tensor([False, True, False]))
    torch.testing.assert_close(singleton.access_prior_agreement, torch.ones(2, dtype=torch.double))
    assert singleton.normalized_entropy.count_nonzero() == 0
    for candidate in (torch.zeros(3, dtype=torch.bool),):
        empty = _row(scores, prior, candidate=candidate)
        assert empty.access_prior_agreement.count_nonzero() == empty.context.count_nonzero() == empty.strength.count_nonzero() == 0
    empty = _row(scores[:, :0], prior[:0])
    assert empty.access_prior_agreement.count_nonzero() == empty.context.count_nonzero() == empty.strength.count_nonzero() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_subnormal_priors_use_unfloored_normalization_and_actual_probabilities(dtype):
    tiny = torch.finfo(dtype).tiny
    prior = torch.tensor([tiny / 8, 3 * tiny / 8], dtype=dtype)
    scores = torch.zeros((1, 2), dtype=dtype)
    result = _row(scores, prior)
    # Historical probability flooring makes p=(.5,.5), despite q=(.25,.75).
    torch.testing.assert_close(result.probabilities, torch.tensor([[.5, .5]], dtype=dtype))
    expected = torch.tensor([(.75 ** .5)], dtype=dtype)
    torch.testing.assert_close(result.access_prior_agreement, expected, rtol=1e-5 if dtype == torch.float32 else 1e-12, atol=0)
    assert 0 < result.access_prior_agreement.item() < 1
    singleton = _row(scores[:, :1], prior[:1])
    torch.testing.assert_close(singleton.access_prior_agreement, torch.ones(1, dtype=dtype))


@pytest.mark.parametrize("dtype,scales", [
    (torch.float32, (1., 1e-15, 1e-20, 1e-30, torch.finfo(torch.float32).tiny / 128)),
    (torch.float64, (1., 1e-15, 1e-100, 1e-300, torch.finfo(torch.float64).tiny / 128)),
])
@pytest.mark.parametrize("count", [2, 3, 4, 7, 192])
def test_equal_probabilities_remain_finite_and_stationary_across_positive_scales(dtype, scales, count):
    for scale in scales:
        prior = torch.full((count,), scale, dtype=dtype, requires_grad=True)
        scores = torch.zeros((1, count), dtype=dtype, requires_grad=True)
        result = _row(scores, prior)
        torch.testing.assert_close(result.access_prior_agreement, torch.ones(1, dtype=dtype))
        gradients = torch.autograd.grad(result.access_prior_agreement.sum(), (prior, scores))
        for gradient in gradients:
            torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)


def test_roundoff_clamp_does_not_hide_invalid_negative_kl():
    epsilon = torch.finfo(torch.double).eps
    result = _agreement_from_kl(torch.tensor([-epsilon, -.01], dtype=torch.double),
                                torch.zeros(2, dtype=torch.double), torch.ones(2, dtype=torch.bool))
    assert result[0] == 1
    assert torch.isnan(result[1])


def _model_case(*, statistic=AGREEMENT, dimension=2, **kwargs):
    _, scene, query = fixture("local_e_cover")
    base = _base_config()
    if dimension == 3:
        base["coordinate_dim"] = 3
        def third(value, fill):
            return torch.cat((value, torch.full_like(value[..., :1], fill)), -1)
        scene = replace(scene, module_coordinates=third(scene.module_coordinates, .1),
                        environment_coordinates=third(scene.environment_coordinates, .3),
                        coordinate_origin=third(scene.coordinate_origin, 0.),
                        coordinate_scale=third(scene.coordinate_scale, 1.),
                        module_characteristic_lengths=third(scene.module_characteristic_lengths, .12),
                        environment_characteristic_lengths=third(scene.environment_characteristic_lengths, .1))
        query = replace(query, coordinates=third(query.coordinates, .2))
    model = DetailAnchoredMemberRoutingCore(base, query_tile_size=4,
                                            environment_read_statistic=statistic, **kwargs).double()
    return model, scene, query


def _direct_fields(model, prepared, query, mode):
    """Literal row oracle; no packed reductions or coalesced member values."""
    states = model._query_states(prepared, query)
    normalized = model._routing_features(states)
    table = getattr(prepared.e_access_directory, mode)
    batches = []
    for batch in range(query.batch_size):
        fields = []
        for query_index in range(query.num_queries):
            context = {role: states.new_zeros(model.context_dim) for role in ("M", "E")}
            for address in range(query.anchor_indices.shape[-1]):
                row = table.row(batch, int(query.anchor_indices[batch, query_index, address]))
                for role in context:
                    selected = row.is_module if role == "M" else ~row.is_module
                    slots = row.member_index[selected] - (prepared.scene.num_modules if role == "E" else 0)
                    batch_ids = torch.full_like(slots, batch)
                    query_ids = torch.full_like(slots, query_index)
                    geometry = model._pair_geometry(prepared.scene, query, role, torch.stack((batch_ids, query_ids, slots), -1))
                    keys = prepared.member_keys_M if role == "M" else prepared.member_keys_E
                    scorer = model.member_router.member_M if role == "M" else model.member_router.member_E
                    scores = scorer(torch.cat((normalized[batch, query_index].expand(len(slots), -1),
                                               model._routing_features(keys)[batch, slots], geometry), -1)).squeeze(-1)
                    values, _ = model._selected_member_values(prepared, query, states, role, batch_ids, query_ids, slots)
                    eligible = (prepared.scene.module_mask[batch].sum() if role == "M" else
                                (prepared.scene.environment_mask[batch] & (prepared.scene.environment_measure[batch] > 0)).sum())
                    result = anchored_row_read(scores[None], row.access_weight[selected],
                                               torch.ones_like(slots, dtype=torch.bool), values,
                                               normalized[batch, query_index][None], model.typed_read_gates[role], eligible,
                                               query.query_mask[batch, query_index:query_index + 1],
                                               score_calibration=model.score_calibration,
                                               read_statistic=model.environment_read_statistic if role == "E" else ENTROPY)
                    context[role] = context[role] + query.anchor_weights[batch, query_index, address] * result.context[0]
            combined = torch.cat((states[batch, query_index], context["M"], context["E"]))
            fields.append(model.member_router.joint_head(model.member_router.joint_trunk(combined)) * query.query_mask[batch, query_index])
        batches.append(torch.stack(fields))
    return torch.stack(batches)


@pytest.mark.parametrize("mode", ["full", "restricted"])
@pytest.mark.parametrize("dimension", [2, 3])
def test_packed_candidate_matches_float64_direct_fields_and_all_gradients(mode, dimension):
    model, scene, query = _model_case(dimension=dimension)
    model.eval()
    reference = copy.deepcopy(model)
    actual = model.decode(model.prepare(scene), query, intervention={"read_mode": mode}, return_trace=True)
    expected = _direct_fields(reference, reference.prepare(scene), query, mode)
    torch.testing.assert_close(actual.joint_fields, expected, rtol=1e-10, atol=1e-11)
    names, parameters = zip(*model.named_parameters())
    reference_parameters = dict(reference.named_parameters())
    actual_gradients = torch.autograd.grad(actual.joint_fields.square().sum(), parameters + (query.coordinates,),
                                          allow_unused=True, retain_graph=True)
    expected_gradients = torch.autograd.grad(expected.square().sum(), tuple(reference_parameters[name] for name in names) + (query.coordinates,),
                                            allow_unused=True)
    for name, actual_gradient, expected_gradient in zip(names + ("query coordinates",), actual_gradients, expected_gradients):
        assert (actual_gradient is None) == (expected_gradient is None), name
        if actual_gradient is not None:
            torch.testing.assert_close(actual_gradient, expected_gradient, rtol=2e-8, atol=2e-9, msg=name)
    assert actual.trace["environment_read_statistic"] == AGREEMENT


@pytest.mark.parametrize("statistic", [ENTROPY, AGREEMENT])
def test_partial_tile_checkpoint_paired_decode_matches_standalone(statistic):
    model, scene, query = _model_case(statistic=statistic)
    model.query_tile_size = 3  # Four queries exercise a partial final tile.
    reference = copy.deepcopy(model)
    full, restricted, counts = model.decode_paired(model.prepare(scene), query)
    prepared = reference.prepare(scene)
    expected = [reference.decode(prepared, query, intervention={"read_mode": mode}) for mode in ("full", "restricted")]
    for output, target in zip((full, restricted), expected):
        torch.testing.assert_close(output.joint_fields, target.joint_fields, rtol=0, atol=0)
    (full.joint_fields.square().sum() + restricted.joint_fields.square().sum()).backward(retain_graph=True)
    sum(output.joint_fields.square().sum() for output in expected).backward()
    for (name, parameter), (_, other) in zip(model.named_parameters(), reference.named_parameters()):
        assert (parameter.grad is None) == (other.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, rtol=2e-8, atol=2e-9, msg=name)
    assert counts["query_unique_union_raw_score_pairs_E"] == expected[0].work_counts["query_unique_union_raw_score_pairs_E"]


def _assert_trace_agreement(trace):
    for read_index, expected in enumerate(trace["anchor_read_access_prior_agreement_E"]):
        chosen = (trace["anchor_read_member_read_index"] == read_index) & ~trace["anchor_read_is_module"]
        prior = trace["anchor_read_access_prior"][chosen]
        probabilities = trace["anchor_read_probabilities"][chosen]
        actual = (-(probabilities * (probabilities.log() - (prior / prior.sum()).log())).sum()).exp() if len(prior) else expected.new_zeros(())
        torch.testing.assert_close(expected, actual, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("mode", ["full", "restricted"])
def test_measure_only_intervention_uses_its_actual_priors_and_preserves_support(mode):
    model, scene, query = _model_case()
    model.eval()
    prepared = model.prepare(scene)
    ordinary = model.decode(prepared, query, intervention={"read_mode": mode}, return_trace=True)
    measured = model.decode(prepared, query, intervention={"read_mode": mode, "within_role_access_prior": "measure_only"}, return_trace=True)
    _assert_trace_agreement(measured.trace)
    assert torch.equal(measured.trace["anchor_read_member_index"], ordinary.trace["anchor_read_member_index"])
    assert not torch.equal(measured.trace["anchor_read_access_prior"], ordinary.trace["anchor_read_access_prior"])
    # A permanent measure-only option is the same numerical operation.
    config = model.get_config()
    config["within_role_access_prior"] = "measure_only"
    fixed = anchored_core_from_config(config).double().eval()
    fixed.load_state_dict(model.state_dict())
    expected = fixed.decode(fixed.prepare(scene), query, intervention={"read_mode": mode}, return_trace=True)
    torch.testing.assert_close(measured.joint_fields, expected.joint_fields, rtol=0, atol=0)


@pytest.mark.parametrize("special_source", [False, True])
def test_candidate_preserves_module_and_probability_paths_including_source_ell(special_source):
    control, scene, query = _model_case(statistic=ENTROPY)
    candidate = copy.deepcopy(control)
    candidate.environment_read_statistic = AGREEMENT
    prepared = control.prepare(scene)
    states = control._query_states(prepared, query)
    packed = control._packed_memberships(prepared, query, prepared.e_access_directory.full, {})
    if special_source:
        packed["source_ell"] = torch.linspace(-2., 1., len(packed["prior"]), dtype=torch.double)
    union = torch.unique(packed["pair_key"], sorted=True)
    raw, normalized, _ = control._raw_union_scores(prepared, query, states, union)
    old = control._read_packed(prepared, query, states, normalized, packed, union, raw, return_trace=True)
    new = candidate._read_packed(prepared, query, states, normalized, packed, union, raw, return_trace=True)
    for key in ("anchor_read_probabilities", "anchor_read_calibrated_scores", "anchor_read_access_prior", "context_M", "anchor_read_strength_M"):
        torch.testing.assert_close(new[1][key], old[1][key], rtol=0, atol=0)
    assert old[2] == new[2]
    _assert_trace_agreement(new[1])
    assert not torch.equal(new[1]["anchor_read_strength_E"], old[1]["anchor_read_strength_E"])


def test_fixed_packed_read_subdivision_preserves_aggregated_prior_score_value_gradients():
    model, scene, query = _model_case()
    model.eval()
    prepared = model.prepare(scene)
    states = model._query_states(prepared, query)
    packed = model._packed_memberships(prepared, query, prepared.e_access_directory.full, {})
    prior = packed["prior"].detach().clone().requires_grad_()
    packed["prior"] = prior
    union = torch.unique(packed["pair_key"], sorted=True)
    raw, normalized, _ = model._raw_union_scores(prepared, query, states, union)
    raw = raw.detach().clone().requires_grad_()
    original = model._read_packed(prepared, query, states, normalized, packed, union, raw, return_trace=True)
    # Split only the E read records and tie their original-member score/value.
    # Contextualization and prepared access membership are deliberately fixed.
    indices, fractions = [], []
    for index, is_module in enumerate(packed["is_module"].tolist()):
        indices.extend([index] if is_module else [index, index])
        fractions.extend([1.] if is_module else [.3, .7])
    mapping = torch.tensor(indices)
    divided = dict(packed)
    for key in ("read_id", "entries", "members", "original", "is_module", "pair_key"):
        divided[key] = packed[key][mapping]
    divided["prior"] = prior[mapping] * prior.new_tensor(fractions)
    split = model._read_packed(prepared, query, states, normalized, divided, union, raw, return_trace=True)
    for key in ("anchor_read_access_prior_agreement_E", "anchor_read_strength_E", "context_E", "context_M"):
        torch.testing.assert_close(split[1][key], original[1][key], rtol=1e-12, atol=1e-13)
    torch.testing.assert_close(split[0], original[0], rtol=1e-12, atol=1e-13)
    variables = (prior, raw, prepared.member_values_E)
    expected = torch.autograd.grad(original[0].square().sum(), variables, retain_graph=True)
    actual = torch.autograd.grad(split[0].square().sum(), variables)
    for gradient, reference in zip(actual, expected):
        torch.testing.assert_close(gradient, reference, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("special_source", [False, True])
def test_packed_subnormal_prior_agreement_uses_actual_probability_branch(special_source):
    model, scene, query = _model_case()
    model.eval()
    prepared = model.prepare(scene)
    states = model._query_states(prepared, query)
    packed = model._packed_memberships(prepared, query, prepared.e_access_directory.full, {})
    packed["prior"] = torch.where(packed["is_module"], packed["prior"],
                                   packed["prior"] * (torch.finfo(torch.double).tiny / 100))
    if special_source:
        packed["source_ell"] = torch.zeros_like(packed["prior"])
    union = torch.unique(packed["pair_key"], sorted=True)
    raw, normalized, _ = model._raw_union_scores(prepared, query, states, union)
    output, trace, _ = model._read_packed(prepared, query, states, normalized, packed, union, raw, return_trace=True)
    assert torch.isfinite(output).all()
    _assert_trace_agreement(trace)


@pytest.mark.parametrize("dtype,scales", [
    (torch.float32, (1., 1e-15, 1e-20, 1e-30, torch.finfo(torch.float32).tiny / 128)),
    (torch.float64, (1., 1e-15, 1e-100, 1e-300, torch.finfo(torch.float64).tiny / 128)),
])
def test_packed_equal_probabilities_remain_finite_and_stationary_across_positive_scales(dtype, scales):
    from honf_forward_core.interaction_reused_member_routing.anchored import (
        _normalized_log_positive_prior, _prior_agreement_terms,
    )
    # Mixed role-local group sizes, including a whole E192 read; the same
    # segmented computation is used by _read_packed before coverage blending.
    counts = torch.tensor([1, 2, 3, 4, 7, 192])
    group = torch.repeat_interleave(torch.arange(len(counts)), counts)
    probabilities = 1 / counts[group].to(dtype)
    for scale in scales:
        prior = torch.full(probabilities.shape, scale, dtype=dtype, requires_grad=True)
        terms = _prior_agreement_terms(probabilities, _normalized_log_positive_prior(prior, group, len(counts)))
        divergence = prior.new_zeros(len(counts)).index_add(0, group, terms)
        magnitude = prior.new_zeros(len(counts)).index_add(0, group, terms.abs())
        agreement = _agreement_from_kl(divergence, magnitude, torch.ones(len(counts), dtype=torch.bool))
        torch.testing.assert_close(agreement, torch.ones_like(agreement))
        gradient = torch.autograd.grad(agreement.sum(), prior)[0]
        torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_packed_execution_equal_probabilities_has_zero_prior_and_score_gradients(dtype):
    model, scene, query = _model_case()
    model = model.to(dtype).eval()
    def convert(record):
        return replace(record, **{field.name: value.to(dtype) for field in fields(record)
                                  if torch.is_tensor(value := getattr(record, field.name)) and value.is_floating_point()})
    scene, query = convert(scene), convert(query)
    prepared = model.prepare(scene)
    states = model._query_states(prepared, query)
    original = model._packed_memberships(prepared, query, prepared.e_access_directory.full, {})
    union = torch.unique(original["pair_key"], sorted=True)
    normalized = model._routing_features(states)
    for scale in (1e-15, 1e-30, torch.finfo(dtype).tiny / 128):
        packed = dict(original)
        prior = torch.where(packed["is_module"], packed["prior"],
                            torch.full_like(packed["prior"], scale)).detach().requires_grad_()
        packed["prior"] = prior
        raw = prior.new_zeros(len(union), requires_grad=True)
        _, trace, _ = model._read_packed(prepared, query, states, normalized, packed, union, raw, return_trace=True)
        agreement = trace["anchor_read_access_prior_agreement_E"]
        torch.testing.assert_close(agreement, torch.ones_like(agreement))
        gradients = torch.autograd.grad(agreement.sum(), (prior, raw), retain_graph=True)
        for gradient in gradients:
            torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)


@pytest.mark.parametrize("role", ["M", "E"])
def test_empty_packed_role_and_structural_own_environment_access(role):
    model, scene, query = _model_case()
    model.eval()
    prepared = model.prepare(scene)
    # self_only retains exactly structural own-E and has no M contribution.
    if role == "M":
        output = model.decode(prepared, query, intervention={"access_intervention": "self_only"}, return_trace=True)
        assert output.trace["context_M"].count_nonzero() == 0
        torch.testing.assert_close(output.trace["anchor_read_access_prior_agreement_E"],
                                   torch.ones_like(output.trace["anchor_read_access_prior_agreement_E"]))
    else:
        states = model._query_states(prepared, query)
        packed = model._packed_memberships(prepared, query, prepared.e_access_directory.full, {})
        keep = packed["is_module"]
        for key in ("read_id", "entries", "members", "prior", "original", "is_module", "pair_key"):
            packed[key] = packed[key][keep]
        union = torch.unique(packed["pair_key"], sorted=True)
        raw, normalized, _ = model._raw_union_scores(prepared, query, states, union)
        _, trace, _ = model._read_packed(prepared, query, states, normalized, packed, union, raw, return_trace=True)
        assert trace["context_E"].count_nonzero() == trace["anchor_read_strength_E"].count_nonzero() == 0
        assert trace["anchor_read_access_prior_agreement_E"].count_nonzero() == 0


@pytest.mark.parametrize("family", ["relation_anchored", "relation_anchored_active"])
def test_public_factories_round_trip_without_changing_default_state_inventory(family):
    baseline = relation_anchored_config(family, _base_config())
    explicit = relation_anchored_config(family, _base_config(), environment_read_statistic=ENTROPY)
    candidate = relation_anchored_config(family, _base_config(), environment_read_statistic=AGREEMENT)
    assert explicit == baseline
    assert "environment_read_statistic" not in baseline
    legacy = build_model(family, baseline)
    model = build_model(family, candidate)
    assert model.get_config() == candidate
    assert list(legacy.state_dict()) == list(model.state_dict())
    for name, value in legacy.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    model.load_state_dict(legacy.state_dict(), strict=True)
    with pytest.raises(ValueError):
        relation_anchored_config(family, _base_config(), environment_read_statistic="unknown")


@pytest.mark.parametrize("kind", ["anchored", "detail", "hyperedge"])
def test_inherited_core_factories_preserve_opt_in_configuration(kind):
    if kind == "anchored":
        original = AnchoredMemberRoutingCore(_base_config(), environment_read_statistic=AGREEMENT)
    elif kind == "detail":
        original = DetailAnchoredMemberRoutingCore(_base_config(), environment_read_statistic=AGREEMENT,
                                                  reader_capability="evidence_strength")
    else:
        original = HyperedgeNonlinearReadCore(_base_config(), environment_read_statistic=AGREEMENT, hyperedge_mode="G")
    config = original.get_config()
    rebuilt = anchored_core_from_config(config)
    assert type(rebuilt) is type(original)
    assert rebuilt.get_config() == config
    rebuilt.load_state_dict(original.state_dict(), strict=True)


def test_explicit_default_preserves_historical_outputs_and_serialization():
    original, scene, query = _model_case(statistic=ENTROPY)
    config = original.get_config()
    assert "environment_read_statistic" not in config
    explicit = anchored_core_from_config({**config, "environment_read_statistic": ENTROPY}).double()
    assert explicit.get_config() == config
    original.eval()
    explicit.eval()
    expected = original.decode(original.prepare(scene), query).joint_fields
    actual = explicit.decode(explicit.prepare(scene), query).joint_fields
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

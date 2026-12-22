"""Exercise private field joins and visit replay independently of any Thermal feature."""

from dataclasses import replace

import numpy as np
import pytest

from honf_inverse_core.assembly.field_bank import (
    AnswerDistribution, FieldAlternative, FieldChangeMargins, FieldExampleJoin, join_examples, total_variation,
)
from honf_inverse_core.assembly.field_bank_sampling import (
    FieldVisitSampler, FocusedPreference, focused_preference_groups, sampling_questions,
)
from honf_inverse_core.assembly.field_encoding import FieldObservation, FieldPreference, FieldRequest
from honf_inverse_core.assembly.field_interventions import (
    EditGroup, InterventionFamily, InterventionSpace, balanced_interventions,
)
from honf_inverse_core.assembly.field_questions import measured_row, weighted_neighborhood, weighted_pattern
from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows


def observation(values):
    values = np.asarray(values, float)
    return FieldObservation(values, np.ones_like(values, dtype=bool), np.array([[1., 2., 3.], [4., 8., 9.]]),
                            np.array([1., 3.]), site_ids=(39, 21), frame="declared frame", scenario=(2, 3))


def test_exact_product_change_and_child_support():
    parent = observation([[3., 5.], [3., 5.]])
    candidate = observation([[4., 7.], [3., 5.]])
    # 4*(7-2) - 3*(5-2) = 11. A change-of-product calculation includes the cross term.
    row = SpatialRow((SpatialTerm(0, (0, 1), 1., 2.),), "weighted product", 1., 11., 11.)
    goal = FieldRequest(compile_rows((row,)))
    wrong = replace(candidate, valid=np.array([[True, False], [True, True]]))
    joined = join_examples(parent, goal, [FieldAlternative("legal", candidate.values, candidate.valid, "class"),
                                         FieldAlternative("masked", wrong.values, wrong.valid, "class")])
    assert joined.indices.tolist() == [0]
    assert joined.probabilities.tolist() == [1.]
    with pytest.raises(ValueError, match="scenario, frame"):
        join_examples(parent, goal, [FieldAlternative("other time", candidate.values, candidate.valid, "class",
                                                     observation=replace(candidate, scenario=(3, 3)))])


def test_measured_and_weak_effective_preference_laws():
    parent = observation([[0.], [0.]])
    goal = FieldRequest(compile_rows((replace(measured_row(parent, "quantity", 0, (0, 1)), low=.15, high=2.1),)))
    alternatives = (
        FieldAlternative("right strong", np.array([[0.], [1.8]]), parent.valid, "position"),
        FieldAlternative("right mild", np.array([[.2], [1.4]]), parent.valid, "position"),
        FieldAlternative("left", np.array([[2.8], [.8]]), parent.valid, "attribute"),
    )
    # Weighted-centered target with the same hard interval for both signs.
    preferred = FieldPreference((0, 1), 0, np.array([-1.5, .5]), 1.)
    left = replace(goal, preferences=(preferred,))
    right = replace(goal, preferences=(replace(preferred, desired=-preferred.desired),))
    exact = FieldExampleJoin(parent, alternatives)
    base = exact.join(goal)
    np.testing.assert_allclose(base.probabilities, [.25, .25, .5])
    np.testing.assert_allclose(base.uniform, [1 / 3] * 3)
    first, second = exact.pair(left, right, preference_only=True)
    assert total_variation(first, second) > .1
    assert np.all(first.probabilities > 0) and np.all(second.probabilities > 0)
    assert first.probabilities[0] > second.probabilities[0]

    class Margin:
        def row(self, row, owners):
            assert owners == ("excluded center",)
            return .6

        def component(self, sites, factor, weights, owners):
            return 0.

    weak = FieldExampleJoin(parent, alternatives, margin=Margin(), excluded_owners=("excluded center",))
    unhinted = weak.join(goal)
    # Only the middle answer survives the enlarged margin.
    np.testing.assert_allclose(unhinted.confidence, [.5, 1., .5])
    assert unhinted.weight == .625
    np.testing.assert_allclose(unhinted.probabilities, [.2, .4, .4])
    first, second = weak.pair(left, right, preference_only=True)
    assert .5 < first.weight < 1. and .5 < second.weight < 1.
    np.testing.assert_allclose(first.probabilities.sum(), 1.)
    np.testing.assert_allclose(second.probabilities.sum(), 1.)
    assert total_variation(first, second) > .1


def test_empirical_owner_exclusions_and_progress_pair():
    parent = observation([[0.], [0.]])
    measured = np.zeros((22, 2, 1))
    frozen = measured.copy()
    frozen[1::2] = np.arange(1, 12)[:, None, None] / 10.
    margin = FieldChangeMargins(measured, np.ones_like(measured, bool), frozen, np.ones_like(frozen, bool),
                                np.arange(0, 22, 2), np.arange(1, 22, 2), tuple(range(22)))
    row = measured_row(parent, "quantity", 0, (0, 1))
    assert margin.row_details(row) == pytest.approx((1., 11, 11))
    assert margin.row_details(row, (21,)) == pytest.approx((.91, 10, 10))
    assert np.isnan(margin.row(row, (20, 19)))
    positive = FieldRequest(compile_rows((replace(row, low=1., high=2.),)))
    negative = FieldRequest(compile_rows((replace(row, low=-2., high=-1.),)))
    values = tuple(np.full_like(parent.values, value) for value in (1.3, .5, -.7, .05))
    alternatives = [FieldAlternative(str(i), value, parent.valid, "position") for i, value in enumerate(values)]
    joined = FieldExampleJoin(parent, alternatives)
    a, b = joined.pair(positive, negative)
    assert a.progress and b.progress
    assert a.indices.tolist() == [1] and b.indices.tolist() == [2]


def test_partial_preference_reversal_keeps_hard_confidence_and_common_projections():
    parent = observation(np.zeros((2, 2)))
    guard = SpatialRow((SpatialTerm(0, (1,), 1.),), "protected quantity", 1., -1., 1., role="guard")
    preferences = (FieldPreference((0,), 0, .75, 1., projection="scalar"),
                   FieldPreference((1,), 1, .5, 1., projection="scalar"))
    left = FieldRequest(compile_rows((guard,)), preferences)
    right = replace(left, preferences=tuple(replace(pref, desired=-pref.desired) for pref in preferences))
    classes = ("movement", "movement", "hold", "transfer", "outside guard")
    valid = parent.valid.copy()
    valid[1, 1] = False
    alternatives = [FieldAlternative(str(i), np.array([[value, protected], [0., 0.]]),
                                     valid if i == 0 else parent.valid, classes[i])
                    for i, (value, protected) in enumerate(zip((1., .96, 0., -1., 1.3), (.88, .2, 0., .2, 1.1)))]

    class Margin:
        def row(self, row, owners):
            return .1

        def component(self, sites, factor, weights, owners):
            return .23

    join = FieldExampleJoin(parent, alternatives, margin=Margin())
    assert join.pair(left, right, preference_only=True) is None
    recovered = join.preference_reversal(left, right)
    assert recovered.unavailable_components == 1
    np.testing.assert_array_equal(recovered.base.indices, [0, 1, 2, 3])
    np.testing.assert_array_equal(recovered.base.confidence, [.5, 1., 1., 1.])
    np.testing.assert_allclose(recovered.base.probabilities, np.array([1., 2., 4., 4.]) / 11.)
    expected = np.array([[0., 0., .5, 1.], [0., 0., .5, 1.], [0., 0., 0., .5], [0., 0., 0., 0.]])
    np.testing.assert_array_equal(recovered.votes, expected)
    assert recovered.gaps[0, 0, 2] > 0 and recovered.strong_gaps[0, 0, 2] < 0
    positive, negative = recovered.answers
    base = recovered.base.probabilities
    assert positive.weight == negative.weight == recovered.base.weight
    assert positive.probabilities.sum() == pytest.approx(1.)
    assert negative.probabilities.sum() == pytest.approx(1.)
    assert min((positive.probabilities / base).min(), (negative.probabilities / base).min()) >= .25
    np.testing.assert_allclose((positive.probabilities + negative.probabilities) / 2., base, rtol=0, atol=1e-16)
    assert recovered.total_variation == pytest.approx(total_variation(positive, negative))

    exchanged = join.preference_reversal(right, left)
    np.testing.assert_array_equal(exchanged.votes, expected.T)
    np.testing.assert_array_equal(exchanged.answers[0].probabilities, negative.probabilities)
    unseen = join.preference_reversal(replace(left, preferences=left.preferences[1:]),
                                      replace(right, preferences=right.preferences[1:]))
    assert unseen.unavailable_components == 1 and not unseen.votes.any() and unseen.total_variation == 0.
    assert join.preference_reversal(left, right, eligible=[True, False, False, False, False]) is None
    with pytest.raises(ValueError, match="opposite"):
        join.preference_reversal(left, left)


def test_focused_visits_displace_one_weak_slot_and_neutralize_only_its_labels():
    base = AnswerDistribution(np.arange(3), np.ones(3) / 3., 1., np.ones(3) / 3., np.ones(3) / 3.,
                              np.ones(3), np.zeros(3), False, False)
    positive = replace(base, probabilities=np.array([.55, .25, .2]), weight=.75)
    negative = replace(base, probabilities=np.array([.15, .25, .6]), weight=.5)
    second_single = replace(negative, weight=1.)
    questions = sampling_questions({"independent": ((0, base),)},
                                   {kind: (((0, 1), (positive, negative)),)
                                    for kind in ("hard_reversal", "preference")},
                                   np.arange(3).reshape(3, 1, 1), ("hold", "move", "transfer"))

    def choice(start, witness):
        return FocusedPreference((start, start + 1), witness, (positive, negative), (positive, second_single))

    focus = focused_preference_groups((
        ("bounded", choice(2, (0, 1))), ("bounded", choice(4, (0, 1))),
        ("bounded", choice(6, (0, 2))), ("fixed", choice(8, (1, 2))),
    ))
    baseline, sampler, control = [FieldVisitSampler(23) for _ in range(3)]
    focused_by_pair = {}
    bounded_witnesses = []
    for epoch in range(1, 65):
        if epoch == 18:
            restored = FieldVisitSampler(23)
            restored.load_state_dict(sampler.state_dict())
            sampler = restored
        original = baseline.visit(5, questions, questions)
        focused = sampler.visit(5, questions, questions, focus=focus)
        neutral = control.visit(5, questions, questions, focus=focus, neutral=True)
        assert len(focused.flows) == len(neutral.flows) == 12
        assert len(focused.pairs) == len(neutral.pairs) == 2
        assert focused.pairs[0].request_indices == original.pairs[0].request_indices
        np.testing.assert_array_equal(focused.pairs[0].probabilities, original.pairs[0].probabilities)
        for slot, (old, new, pooled) in enumerate(zip(original.flows, focused.flows, neutral.flows, strict=True)):
            if epoch % 4 != 2 or slot != 10:
                assert (new.request_index, new.answer_index, new.weight) == (old.request_index, old.answer_index, old.weight)
                assert (pooled.request_index, pooled.answer_index, pooled.weight) == (old.request_index, old.answer_index, old.weight)
        if epoch % 4 != 2:
            assert focused.displacement is None and neutral.displacement is None
            np.testing.assert_array_equal(neutral.pairs[1].probabilities, original.pairs[1].probabilities)
            continue

        pair, pooled = focused.pairs[1], neutral.pairs[1]
        displaced = focused.displacement
        assert pair.kind == "preference" and pair.request_indices == pooled.request_indices
        assert pair.weight == pooled.weight == .5
        assert displaced.single.request_index == original.flows[10].request_index
        assert displaced.single.answer_index == original.flows[10].answer_index
        assert displaced.fallback and focused.audit["weak_fallback"] == original.audit["weak_fallback"] - 1
        assert displaced.pair.request_indices == original.pairs[1].request_indices
        np.testing.assert_array_equal(pooled.oriented_probabilities, pair.probabilities)
        np.testing.assert_array_equal(pooled.probabilities, np.broadcast_to(pair.probabilities.mean(axis=0), (2, 3)))
        assert focused.flows[10].request_index == neutral.flows[10].request_index == pair.request_indices[displaced.orientation]
        assert neutral.flows[10].weight == .875
        mixed = (.75 * positive.probabilities + second_single.probabilities) / 1.75
        assert neutral.flows[10].sampling_probability == mixed[neutral.flows[10].answer_index]
        focused_by_pair.setdefault(pair.request_indices, []).append(displaced.orientation)
        if epoch % 8 == 2:
            assert pair.request_indices[0] < 8
            bounded_witnesses.append(displaced.witness)
        else:
            assert pair.request_indices == (8, 9)
    assert len(focused_by_pair) == 4
    assert all(all(a != b for a, b in zip(signs, signs[1:])) for signs in focused_by_pair.values())
    assert all(first != second for first, second in zip(bounded_witnesses[::2], bounded_witnesses[1::2], strict=True))
    state = sampler.state_dict()
    sampler.visit(5, questions, questions, monitor=True, focus=focus)
    assert sampler.state_dict() == baseline.state_dict() == control.state_dict() == state


def test_weighted_support_and_reproducible_balanced_visit():
    parent = observation([[0.], [0.]])
    rng = np.random.default_rng(3)
    assert weighted_neighborhood(parent, 0, 4., rng) == (0, 1)
    hint = weighted_pattern(parent, (0, 1), 0, 2., rng, kind="ramp", amplitude=.5)
    weights = parent.measure / parent.measure.sum()
    assert weights @ hint.desired == pytest.approx(0.)
    assert weights @ np.square(hint.desired) == pytest.approx(1.)
    row = replace(measured_row(parent, "quantity", 0, (0, 1)), high=.5)
    request = FieldRequest(compile_rows((row,)))
    bank = FieldExampleJoin(parent, [FieldAlternative("hold", parent.values, parent.valid, "hold", True)])
    answered = bank.join(request)
    questions = sampling_questions({"independent": ((0, answered),)}, {}, np.zeros((1, 2, 1)), ("hold",))
    missing = sampling_questions({}, {}, np.empty((0, 2, 1)), ())
    original = FieldVisitSampler(23)
    first = original.visit(5, questions, missing)
    assert len(first.flows) == 8 and first.audit["fallback"] == 6 and first.audit["weak_empty"] == 4
    state = original.state_dict()
    original.visit(5, questions, missing, monitor=True)
    assert original.state_dict() == state
    restored = FieldVisitSampler(23)
    restored.load_state_dict(state)
    again = restored.visit(5, questions, missing)
    next_visit = original.visit(5, questions, missing)
    assert [entry.answer_index for entry in again.flows] == [entry.answer_index for entry in next_visit.flows]
    assert restored.state_dict() == original.state_dict()


def test_balanced_rays_share_conserved_projection_and_leave_locks_fixed():
    origin = np.array([[.5, .5], [.5, .5], [.5, .5]])
    free = np.array([[True, False], [True, False], [False, False]])
    resource = np.array([[1., 0.], [1., 0.], [1., 0.]])
    space = InterventionSpace(origin, free, [[1., 1.], [2., 1.], [1., 1.]], 0., 1.,
                              lambda trial, active, law: (trial, False, None),
                              lambda trial: trial.tobytes().hex(), lambda left, right: np.linalg.norm(left - right),
                              conserved_equalities=(resource,))
    family = InterventionFamily("coordinated", (EditGroup((0,), ((.01, .03), (.03, .08)), min_owners=2),),
                                ("conserved",))
    result = balanced_interventions(space, (family,), (421, 7), count=4)
    assert all(slot.values is not None and slot.static_attempts <= 8 for slot in result)
    assert [slot.regime for slot in result] == [0, 0, 1, 1]
    for first, second in zip(result[::2], result[1::2], strict=True):
        np.testing.assert_allclose(first.values + second.values, 2 * origin)
        assert first.values[:, 0].sum() == pytest.approx(origin[:, 0].sum())
        np.testing.assert_array_equal(first.values[~free], origin[~free])


def test_hard_replay_retains_two_sided_progress_and_requires_a_guard():
    from types import SimpleNamespace
    from honf_inverse_core.assembly.field_replay import protected_reversals

    first = AnswerDistribution(np.arange(2), np.array([1., 0.]), .5, np.ones(2), np.ones(2),
                               np.ones(2), np.zeros(2), True, False)
    answers = first, replace(first, probabilities=np.array([0., 1.]), weight=.75)
    questions = sampling_questions({}, {"hard_reversal": [((k, k + 1), answers) for k in (0, 2, 4)]},
                                   np.arange(2).reshape(2, 1, 1), ("move", "transfer"))

    def request(*roles):
        rows = tuple(SimpleNamespace(role=role) for role in roles)
        return SimpleNamespace(hard=SimpleNamespace(rows=rows))

    requests = [request("demand", "guard")] * 2 + [request("demand", "demand")] * 2
    requests += [request("demand", "demand", "guard")] * 2
    [(parent, visit)] = list(protected_reversals(3, requests, questions))
    (example,) = visit.pairs
    assert parent == 3 and example.request_indices == (4, 5)
    assert example.progress and example.weak and example.weight == .5
    np.testing.assert_array_equal(example.probabilities, np.eye(2))

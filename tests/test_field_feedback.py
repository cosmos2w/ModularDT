from dataclasses import dataclass, replace

import numpy as np
import pytest

from honf_inverse_core.assembly.field_encoding import FieldObservation, FieldPreference, FieldRequest
from honf_inverse_core.assembly.field_feedback import FieldRealization, FieldStateRead, run_field_feedback
from honf_inverse_core.assembly.field_feedback_goals import (
    FieldSupportUnavailable, evaluate_field_goal, remaining_field_request,
)
from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows


@dataclass(frozen=True)
class ObservedScene:
    observation: FieldObservation


def observation(change=0., *, scenario=('clock_seconds', 12), masked=None):
    valid = np.ones((2, 2), dtype=bool)
    if masked is not None:
        valid[masked] = False
    return FieldObservation(np.array([[1. + change, 2.], [3. + 2. * change, 5.]]), valid,
                            np.array([[0., 0., 3.], [1., 2., 1.]]), np.array([1., 3.]),
                            ('irregular_site', 'stopped_well'), 'fixture_frame', scenario)


def test_residual_preserves_product_absolute_and_guard_semantics():
    start, parent = observation(), observation(.5)
    demand = SpatialRow((SpatialTerm(0, (0, 1), 1., 1.),), 'weighted product', 1., 2., 3.)
    guard = SpatialRow((SpatialTerm(1, (0,), 1.),), 'absolute pressure', 2., 3.4, 4.1,
                       role='guard', mode='absolute')
    preference = FieldPreference((0, 1), 0, [0., 2.], [1., 1.])
    original = FieldRequest(compile_rows((demand, guard)), (preference,))
    result = remaining_field_request(original, start, parent)
    rows = {row.dimension: row for row in result.hard.rows}
    assert (rows[demand.dimension].low, rows[demand.dimension].high) == (1.5, 2.5)
    assert rows[guard.dimension].low == pytest.approx(-.6)
    assert rows[guard.dimension].high == pytest.approx(.1)
    assert rows[guard.dimension].mode == 'relative'
    np.testing.assert_allclose(result.preferences[0].desired, [-1.125, .375])
    assert evaluate_field_goal(original, start, parent).guards_preserved
    assert not evaluate_field_goal(original, start, parent).passed


def test_missing_hard_or_optional_support_and_clock_mismatch():
    start = observation()
    demand = SpatialRow((SpatialTerm(0, (0,), 1.),), 'pressure', 1., -1., 1.)
    pref = FieldPreference((0, 1), 1, 0., 1., projection='full')
    goal = FieldRequest(compile_rows((demand,)), (pref,))
    missing_preference = observation(.2, masked=(1, 1))
    soft = evaluate_field_goal(goal, start, missing_preference)
    assert soft.passed and soft.missing_preferences == 1
    assert remaining_field_request(goal, start, missing_preference).preferences == ()
    assert not evaluate_field_goal(goal, start, observation(.2, masked=(0, 0))).available
    with pytest.raises(FieldSupportUnavailable):
        remaining_field_request(goal, start, observation(.2, masked=(0, 0)))
    with pytest.raises(FieldSupportUnavailable):
        evaluate_field_goal(goal, start, observation(.2, scenario=('clock_seconds', 13)))


def test_feedback_updates_twice_bills_before_actions_and_keeps_parent_on_failed_read():
    charges, calls = [], []
    goal = FieldRequest(compile_rows((SpatialRow((SpatialTerm(0, (0,), 1.),), 'pressure', 1., 1.9, 2.1),)))

    def read(state):
        assert charges[-1][0] == 'observation'
        calls.append(state)
        key = 'stale' if state == 3. else str(state)
        return FieldStateRead(key, ObservedScene(observation(state)))

    def propose(parent, request, key):
        assert charges[-1] == ('proposal', len(calls) - 1, parent.read.identity)
        assert request.hard.rows[0].low == pytest.approx(1.9 - parent.state)
        return np.array([key - parent.state], dtype=float)

    def correct(parent, request, action):
        action[:] += .25
        return action

    def realize(parent, request, corrected):
        return FieldRealization(float(parent.state + corrected[0] - .25))

    result = run_field_feedback(0., goal, identify=str, observe=read, sample=propose, correct=correct,
                                realize=realize, budget=3, draws_per_round=1, random_keys=(1., 3., 2.),
                                on_charge=lambda *row: charges.append(row))
    assert calls == [0., 1., 3., 2.]
    assert (result.initial.state, result.parent.state, result.best_edit.state, result.incumbent.state) == (0., 2., 2., 2.)
    assert [row.parent.state for row in result.rounds] == [1., 1., 2.]
    assert (result.reads, result.attempts, result.first_solution_round) == (4, 3, 3)
    assert 'different layout' in result.rounds[1].attempts[0].failure
    assert result.rounds[0].attempts[0].proposal[0] == 1.
    assert result.rounds[0].attempts[0].corrected[0] == 1.25
    assert result.initial.observation.values[0, 0] == 1.


def test_feedback_keeps_stopping_record_and_reuses_only_exact_results():
    baseline = 0.
    original_read = FieldStateRead(str(baseline), ObservedScene(observation()))
    goal = FieldRequest(compile_rows((SpatialRow((SpatialTerm(0, (0,), 1.),), 'pressure', 1., .9, 1.1),)))
    calls = []

    def observe(state):
        calls.append(state)
        return replace(original_read, identity=str(state), scene=ObservedScene(observation(state)))

    result = run_field_feedback(baseline, goal, identify=str, observe=observe, initial_read=original_read,
                                sample=lambda parent, request, key: key,
                                realize=lambda parent, request, action: FieldRealization(action), budget=5,
                                draws_per_round=2, random_keys=(1., 1., 2., 0., 2.),
                                repeat_initial=True, fixed_prefix=True)
    assert calls == [1., 2.]
    assert (result.attempts, result.reads, result.first_solution_round) == (5, 2, 1)
    assert result.parent is result.initial
    assert result.incumbent.state == result.best_edit.state == 1.
    assert [attempt.observed for batch in result.rounds for attempt in batch.attempts] == [True, False, True, False, False]


def test_batched_feedback_records_an_unsupported_prefix_at_the_accepted_parent():
    goal = FieldRequest(compile_rows((SpatialRow((SpatialTerm(0, (0,), 1.),), 'pressure', 1., 1.9, 2.1),)))
    charges, rounds, proposals = [], [], []

    def read(state):
        return FieldStateRead(str(state), ObservedScene(observation(state)))

    def compile_goal(goal, original, current):
        if current.values[0, 0] > original.values[0, 0]:
            raise FieldSupportUnavailable('mandatory site no longer available for this request')
        return remaining_field_request(goal, original, current)

    def propose(parent, request, keys):
        assert charges[-2:] == [('proposal', 0, '0.0'), ('proposal', 1, '0.0')]
        proposals.append(keys)
        return tuple(keys)

    def correct(parent, request, actions):
        assert actions == (.5, .5)
        assert request.hard.rows[0].low == 1.9
        return tuple(value + .25 for value in actions)

    result = run_field_feedback(
        0., goal, identify=str, observe=read, realize=lambda parent, request, action: FieldRealization(action),
        sample_batch=propose, correct_batch=correct, random_keys=(.5, .5, 1., 1., 1.5, 1.5),
        budget=6, fixed_prefix=True, compile_request=compile_goal,
        on_charge=lambda *item: charges.append(item), on_round=rounds.append,
    )
    assert proposals == [(.5, .5)]
    assert len(rounds) == 3 and result.attempts == 6 and result.reads == 2
    assert [attempt.observed for attempt in rounds[0].attempts] == [True, False]
    assert [item.incumbent.state for item in rounds] == [.75, .75, .75]
    assert [item.parent.state for item in rounds] == [.75, .75, .75]
    assert all('mandatory site' in attempt.failure for row in rounds[1:] for attempt in row.attempts)
    assert charges[-4:] == [('proposal', slot, '0.75') for slot in range(2, 6)]


def test_verification_precedes_eligibility_and_preserves_public_parent():
    goal = FieldRequest(compile_rows((
        SpatialRow((SpatialTerm(0, (0,), 1.),), 'target', 1., 1.9, 2.1),
        SpatialRow((SpatialTerm(1, (0,), 1.),), 'guard', 1., -.1, 1.5, role='guard'),
    )))
    verified, parents = [], []

    def verify(aim, root, child):
        verified.append(child.identity)
        change = float(child.identity)
        corrected = observation(change)
        values = corrected.values.copy()
        values[1, 0] = 3. + (2. if change == .5 else 0.)
        corrected = replace(corrected, values=values)
        return evaluate_field_goal(aim, root.scene.observation, corrected), change / 2

    def sample(parent, request, keys):
        parents.append((parent.state, parent.observation.values[1, 0]))
        return keys

    result = run_field_feedback(
        0., goal, identify=str, observe=lambda s: FieldStateRead(str(s), ObservedScene(observation(s))),
        realize=lambda parent, request, action: FieldRealization(action), sample_batch=sample, verify=verify,
        budget=4, random_keys=(.5, 1., .5, 0.), fixed_prefix=True)
    assert verified == ['0.0', '0.5', '1.0']
    assert parents == [(0., 3.), (1., 5.)]
    assert result.incumbent.state == 1. and result.incumbent.score.guards_preserved
    assert not result.incumbent.public_score.guards_preserved
    assert not result.rounds[0].attempts[0].snapshot.score.guards_preserved


def test_return_a_safe_improvement_while_restarting_the_next_request():
    goal = FieldRequest(compile_rows((SpatialRow((SpatialTerm(0, (0,), 1.),), 'pressure', 1., 1.9, 2.1),)))
    sources = []

    def propose(parent, request, key):
        sources.append(parent.state)
        return key

    result = run_field_feedback(
        0., goal, identify=str, observe=lambda state: FieldStateRead(str(state), ObservedScene(observation(state))),
        sample=propose, realize=lambda parent, request, action: FieldRealization(action),
        budget=3, draws_per_round=1, random_keys=(1., 1.5, .5), fixed_prefix=True,
        allow_update=lambda start, incumbent: incumbent.state == 1.)
    assert sources == [0., 1., 0.]
    assert result.incumbent.state == 1.5 and result.parent.state == 0.

"""Execute recorded proposals and observe accepted parents under one original goal."""

from copy import deepcopy
from dataclasses import dataclass

from .field_feedback_goals import FieldGoalScore, FieldSupportUnavailable, evaluate_field_goal, remaining_field_request


@dataclass(frozen=True)
class FieldStateRead:
    identity: str
    scene: object


@dataclass(frozen=True)
class FeedbackSnapshot:
    state: object
    read: FieldStateRead
    score: FieldGoalScore

    @property
    def observation(self):
        return self.read.scene.observation


@dataclass(frozen=True)
class FieldRealization:
    state: object | None
    reason: str | None = None


@dataclass(frozen=True)
class FeedbackAttempt:
    slot: int
    random_key: object
    proposal: object
    corrected: object
    realized: FieldRealization
    snapshot: FeedbackSnapshot | None
    observed: bool
    failure: str | None


@dataclass(frozen=True)
class FeedbackRound:
    source: FeedbackSnapshot
    request: object
    attempts: tuple[FeedbackAttempt, ...]
    parent: FeedbackSnapshot
    incumbent: FeedbackSnapshot
    best_edit: FeedbackSnapshot | None


@dataclass(frozen=True)
class FieldFeedbackResult:
    initial: FeedbackSnapshot
    parent: FeedbackSnapshot
    incumbent: FeedbackSnapshot
    best_edit: FeedbackSnapshot | None
    rounds: tuple[FeedbackRound, ...]
    attempts: int
    reads: int
    first_solution_round: int | None


def _checked_read(state, identity, observe):
    read = observe(state)
    if read.identity != identity:
        raise FieldSupportUnavailable("Observer returned a read for a different layout")
    return read


def run_field_feedback(start, goal, *, identify, observe, sample, realize, budget, draws_per_round=2,
                       random_keys=None, initial_read=None, correct=None, online_rank=None, repeat_initial=False,
                       fixed_prefix=False, on_charge=None, compile_request=remaining_field_request,
                       evaluate=evaluate_field_goal):
    """Observe an immutable start and charge each proposal before executing it.

    The adapter returns immutable states and identities that include their fixed
    conditions and ordered owners. ``observe(state)`` returns a ``FieldStateRead``.
    ``sample(parent, request, key)`` and an optional ``correct(parent, request, action)``
    return actions, then ``realize(parent, request, action)`` returns a ``FieldRealization``.
    A recoverable observer failure raises ``FieldSupportUnavailable``. The budget
    counts attempts including failed realization, duplicate input and failed read.
    A reused read must have the exact realized identity. Every scored layout is
    compared with the initial read. Alternate online ranking can choose the next
    parent while the protected incumbent retains the original score ordering.
    """
    if type(budget) is not int or budget < 0 or type(draws_per_round) is not int or draws_per_round < 1:
        raise ValueError("A feedback run requires a nonnegative slot budget and positive draws per round")
    keys = tuple(range(budget) if random_keys is None else random_keys)
    if len(keys) != budget:
        raise ValueError("Supply one random key for each budgeted proposal")

    reads = 0

    def read(state, identity, slot):
        nonlocal reads
        reads += 1
        if on_charge is not None:
            on_charge('observation', slot, identity)
        return _checked_read(state, identity, observe)

    initial_id = identify(start)
    original = (read(start, initial_id, None) if initial_read is None
                else _checked_read(start, initial_id, lambda _: initial_read))
    original_fields = original.scene.observation
    initial = FeedbackSnapshot(start, original, evaluate(goal, original_fields, original_fields))
    if not initial.score.available:
        raise FieldSupportUnavailable("The starting observation lacks mandatory field support")
    registry = {initial_id: (initial, None)}
    parent = incumbent = initial
    best_edit = None
    rounds = []
    stop_round = 0 if initial.score.passed else None
    used = 0
    while used < budget and (fixed_prefix or stop_round is None):
        request = compile_request(goal, original_fields, parent.observation)
        batch = []
        for slot in range(used, min(used + draws_per_round, budget)):
            if on_charge is not None:
                on_charge('proposal', slot, parent.read.identity)
            action = sample(parent, request, keys[slot])
            corrected = action if correct is None else correct(parent, request, deepcopy(action))
            realized = realize(parent, request, deepcopy(corrected))
            snapshot, observed, failure = None, False, realized.reason
            if realized.state is not None:
                candidate_id = identify(realized.state)
                if candidate_id not in registry:
                    observed = True
                    try:
                        candidate = read(realized.state, candidate_id, slot)
                        score = evaluate(goal, original_fields, candidate.scene.observation)
                        result = FeedbackSnapshot(realized.state, candidate, score)
                        registry[candidate_id] = (result, None if score.available else 'missing mandatory support')
                    except FieldSupportUnavailable as error:
                        registry[candidate_id] = (None, str(error))
                snapshot, failure = registry[candidate_id]
            batch.append(FeedbackAttempt(slot, keys[slot], action, corrected, realized, snapshot, observed, failure))
        eligible = [item.snapshot for item in batch if item.snapshot is not None
                    and item.snapshot.read.identity != initial_id and item.snapshot.score.available
                    and item.snapshot.score.guards_preserved]
        round_edit = min(eligible, key=lambda item: item.score.rank, default=None)
        if round_edit is not None:
            if best_edit is None or round_edit.score.rank < best_edit.score.rank:
                best_edit = round_edit
            if round_edit.score.rank < incumbent.score.rank:
                incumbent = round_edit
        next_parent = parent
        if not repeat_initial:
            pool = [parent, incumbent, *eligible]
            key = (lambda item: item.score.rank) if online_rank is None else (lambda item: online_rank(initial, item))
            next_parent = min(pool, key=key)
        rounds.append(FeedbackRound(parent, request, tuple(batch), next_parent, incumbent, best_edit))
        parent = next_parent
        used += len(batch)
        if stop_round is None and incumbent.score.passed:
            stop_round = len(rounds)
    return FieldFeedbackResult(initial, parent, incumbent, best_edit, tuple(rounds), used, reads, stop_round)

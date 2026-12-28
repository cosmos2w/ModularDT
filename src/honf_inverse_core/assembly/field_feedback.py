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
    public_score: FieldGoalScore | None = None
    expected_progress: float | None = None

    @property
    def rank(self):
        if self.expected_progress is None:
            return self.score.rank
        return -self.expected_progress, max(self.score.deficits, default=0.)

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
    failure: str | None = None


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


def run_field_feedback(start, goal, *, identify, observe, realize, budget, sample=None, draws_per_round=2,
                       random_keys=None, initial_read=None, correct=None, online_rank=None, repeat_initial=False,
                       fixed_prefix=False, on_charge=None, compile_request=remaining_field_request,
                       evaluate=evaluate_field_goal, sample_batch=None, correct_batch=None,
                       on_round_start=None, on_round=None, verify=None, allow_update=None,
                       choose_return=None):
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

    An optional verifier receives both reads before eligibility. Its point
    decision governs guard survival and its expected progress orders all
    eligible choices including hold. Compilation always uses public fields.

    An optional choose_return(incumbent, eligible) can apply a common tie
    band to the whole batch. Only a nominated, eligible snapshot or the
    incumbent may be returned. Search contexts can evolve independently.

    A batched sampler can receive all keys for a round at once, after every slot
    has been charged. Its optional batch corrector receives those motions with
    the unmodified outer request. The round callbacks bracket request compilation
    through selection. A failed request consumes the scheduled slots in a
    fixed-prefix comparison.
    """
    if type(budget) is not int or budget < 0 or type(draws_per_round) is not int or draws_per_round < 1:
        raise ValueError("A feedback run requires a nonnegative slot budget and positive draws per round")
    keys = tuple(range(budget) if random_keys is None else random_keys)
    if len(keys) != budget:
        raise ValueError("Supply one random key for each budgeted proposal")
    if (sample is None) == (sample_batch is None) or (correct is not None and correct_batch is not None):
        raise ValueError("Use one sampler and at most one corrector")
    if correct_batch is not None and sample_batch is None:
        raise ValueError("A batched corrector requires a batched sampler")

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
    def verified(state, candidate, public):
        if verify is None or not public.available:
            return FeedbackSnapshot(state, candidate, public)
        score, expected = verify(goal, original, candidate)
        return FeedbackSnapshot(state, candidate, score, public, expected)

    if verify is not None:
        initial = verified(start, original, initial.score)
    registry = {initial_id: (initial, None)}
    parent = incumbent = initial
    best_edit = None
    rounds = []
    stop_round = 0 if initial.score.passed else None
    used = 0
    while used < budget and (fixed_prefix or stop_round is None):
        if on_round_start is not None:
            on_round_start(used)
        slots = range(used, min(used + draws_per_round, budget))
        request, request_failure = None, None
        try:
            request = compile_request(goal, original_fields, parent.observation)
        except FieldSupportUnavailable as error:
            if not fixed_prefix:
                raise
            request_failure = str(error)

        def charge(slot):
            if on_charge is not None:
                on_charge('proposal', slot, parent.read.identity)

        actions, corrected_actions = (), ()
        charged_as_batch = request_failure is not None or sample_batch is not None
        if charged_as_batch:
            for slot in slots:
                charge(slot)
            if request_failure is None:
                try:
                    actions = tuple(sample_batch(parent, request, tuple(keys[slot] for slot in slots)))
                except FieldSupportUnavailable as error:
                    if not fixed_prefix:
                        raise
                    request_failure = str(error)
                if request_failure is None:
                    if len(actions) != len(slots):
                        raise ValueError("The sampler must return one action per charged slot")
                    if correct_batch is not None:
                        corrected_actions = tuple(correct_batch(parent, request, deepcopy(actions)))
                        if len(corrected_actions) != len(slots):
                            raise ValueError("The corrector must return one action per charged slot")

        batch = []
        for index, slot in enumerate(slots):
            if request_failure is not None:
                action = corrected = None
                realized = FieldRealization(None, request_failure)
            else:
                if not charged_as_batch:
                    charge(slot)
                action = sample(parent, request, keys[slot]) if sample_batch is None else actions[index]
                if correct_batch is not None:
                    corrected = corrected_actions[index]
                else:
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
                        result = verified(realized.state, candidate, score)
                        registry[candidate_id] = (result, None if result.score.available else 'missing mandatory support')
                    except FieldSupportUnavailable as error:
                        registry[candidate_id] = (None, str(error))
                snapshot, failure = registry[candidate_id]
            batch.append(FeedbackAttempt(slot, keys[slot], action, corrected, realized, snapshot, observed, failure))
        eligible = [item.snapshot for item in batch if item.snapshot is not None
                    and item.snapshot.read.identity != initial_id and item.snapshot.score.available
                    and item.snapshot.score.guards_preserved]
        round_edit = min(eligible, key=lambda item: item.rank, default=None)
        if round_edit is not None:
            if best_edit is None or round_edit.rank < best_edit.rank:
                best_edit = round_edit
            if choose_return is None:
                if round_edit.rank < incumbent.rank:
                    incumbent = round_edit
            else:
                winner = choose_return(incumbent, eligible)
                if winner is not incumbent and not any(winner is item for item in eligible):
                    raise ValueError("A return must be an eligible nomination or the incumbent")
                incumbent = winner
        next_parent = parent
        if allow_update is not None:
            # Restarting changes the next observation frame only. A safe
            # improvement remains the return value even after a restart.
            next_parent = incumbent if allow_update(initial, incumbent) else initial
        elif not repeat_initial:
            pool = [parent, incumbent, *eligible]
            key = (lambda item: item.rank) if online_rank is None else (lambda item: online_rank(initial, item))
            next_parent = min(pool, key=key)
        round_result = FeedbackRound(parent, request, tuple(batch), next_parent, incumbent, best_edit, request_failure)
        rounds.append(round_result)
        parent = next_parent
        used += len(batch)
        if stop_round is None and incumbent.score.passed:
            stop_round = len(rounds)
        if on_round is not None:
            on_round(round_result)
    return FieldFeedbackResult(initial, parent, incumbent, best_edit, tuple(rounds), used, reads, stop_round)

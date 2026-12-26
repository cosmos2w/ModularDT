from types import SimpleNamespace

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.field_pair_progress import PairProgress, pair_objective


@pytest.mark.parametrize('pair', [True, False])
def test_cross_scores_and_independent_noise_swap(pair):
    quality = torch.tensor([[[.1, .3], [.8, .6]], [[.8, .7], [.2, .5]]], requires_grad=True)
    available = torch.ones_like(quality, dtype=torch.bool)
    available[0, 0, 0] = False
    distance = torch.tensor([.04, .01], requires_grad=True)
    value, diversity = pair_objective(quality, available, distance, .2, pair_reward=pair)
    assert diversity[0] == 0
    torch.testing.assert_close(diversity[1], torch.tensor(.1 * (1 - np.exp(-.25)), dtype=torch.float32))
    for axes in ((2,), (0, 1)):
        swapped, _ = pair_objective(quality.flip(axes), available.flip(axes),
                                    distance.flip(0) if 0 in axes else distance, .2, pair_reward=pair)
        torch.testing.assert_close(value, swapped)
    value.backward()
    assert quality.grad[0, 0, 0] == 0 and quality.grad[0, 0, 1] < 0
    assert not quality.grad[0, 1].any() and not quality.grad[1, 0].any()
    if pair:
        assert distance.grad[0] == 0 and distance.grad[1] < 0
    else:
        assert distance.grad is None


def test_tied_draws_share_gradient_and_separation_quality_is_detached():
    q = torch.full((2, 2, 2), .5, requires_grad=True)
    available = torch.ones_like(q, dtype=torch.bool)
    loss, diversity = pair_objective(q, available, torch.zeros(2), .1, pair_reward=True)
    grad, = torch.autograd.grad(loss, q)
    assert not diversity.any()
    torch.testing.assert_close(grad[0, 0], grad[1, 1])
    torch.testing.assert_close(grad[0, 0], torch.full((2,), -1.125 / 4))
    apart, _ = pair_objective(q, available, torch.ones(2), .1, pair_reward=True)
    torch.testing.assert_close(torch.autograd.grad(apart, q)[0], grad)
    assert apart < loss


def test_interleaved_training_budget_and_monitor_selection():
    slots = [SimpleNamespace(slot_key=i) for i in range(1930)]
    study = PairProgress(.05, slots, {'bounded': .01}, pair_reward=True)
    visits = np.zeros(len(slots), dtype=int)
    for epoch in range(1, 1001):
        visits[list(study.selection(epoch, monitor=False))] += 1
    assert visits.min() == 62 and visits.max() == 63 and visits.sum() == 120625
    assert study.selection(1, monitor=True) == study.selection(1000, monitor=True)
    for offset in range(16):
        selected = [epoch for epoch in range(1, 257) if offset in study.selection(epoch, monitor=False)]
        assert len(selected) == len({epoch % 16 for epoch in selected}) == 16


def test_grouped_replay_balances_owners_and_rotates_contrasts_with_recovery():
    from collections import Counter

    from honf_inverse_core.assembly.field_grouped_replay import GroupedReplay

    def record(i, weak):
        pairs = [dict(indices=[0, j], change=kind, category=label, weight=.25 if weak else 1.,
                      probabilities=[[.2, .8], [.7, .3]]) for j, kind, label in (
                     (1, 'direction', 'conflict'), (2, 'strength', 'shared'), (3, 'direction', 'tie'))]
        return dict(source=i, requests=[{}] * 4, weak=weak, law='fixed', pairs=pairs,
                    answer_ids=['second', 'first'], actions=[[[2.]], [[1.]]])

    def make(rows, pair):
        return GroupedReplay(rows, owner=lambda i: i // 2, pack=None, medians={'fixed': .2}, pair_reward=pair,
                             count=16, progress_weight=.05, seed=0, batches=1, device='cpu')

    # The first owner is the sole measured source. The five weak owners
    # receive the excess visits once the measured source reaches the cap.
    rows = [record(0, False)] + [record(i, True) for i in range(2, 12, 2)]
    paired, individual = make(rows, True), make(rows, False)
    originals = paired.strata[0]
    assert max(Counter(q.source // 2 for q in originals).values()) == 6
    assert paired.rates == {False: 6, True: 10} and paired.fallback == 2
    assert [q.slot_key for q in originals] == [q.slot_key for q in individual.strata[0]]
    assert [paired.resolve(q).category for q in originals if not q.pair.weak] == [
        'conflict', 'shared', 'tie', 'shared', 'conflict', 'shared']
    q = next(q for q in originals if q.source == 0)
    assert paired.resolve(q).pair.answer_ids == ('first', 'second')
    state = paired.state_dict()
    state['slots'] = [[*q.slot_key, 1]]
    state['questions'] = [[*paired.resolve(q).question_key, 1]]
    individual.load_state_dict(state)
    assert individual.resolve(q).category == 'tie'
    assert individual.resolve(q).slot_key == q.slot_key

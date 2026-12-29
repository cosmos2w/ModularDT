import numpy as np
import pytest

from honf_inverse_core.assembly.checked_design import correct_changes, nominate_pair, review
from honf_inverse_core.assembly.relocation import RelocationRequest


REQUEST = RelocationRequest(np.eye(2), (True,), 1.)


def test_near_miss_does_not_displace_protected_design():
    rows = [[1., 2.], [1.5, 1.], [2., 3.05], [1., 1.]]
    result = review(REQUEST, rows)
    assert (result.closest, result.protected) == (2, 1)
    assert not result.passed
    np.testing.assert_allclose(result.progress, [0., .5, .95, .95])
    passed = review(REQUEST, rows + [[2., 1.], [3., 2.]])
    assert passed.passed and passed.closest == passed.protected == 4
    assert review(REQUEST, rows[:1]).protected == 0


def test_correction_pinned_at_hold_and_compatible_with_empty_history():
    x = np.array([[[0., 0.]], [[.6, 0.]], [[-.6, 0.]]])
    changes = np.zeros((3, 2))
    corrected = correct_changes(x, changes, x[1:2], [[2., -1.]])
    np.testing.assert_allclose(corrected[0], changes[0], atol=1.e-14)
    assert 0 < corrected[1, 0] < 2 and corrected[1, 1] == -.5 * corrected[1, 0]
    assert abs(corrected[2, 0]) < corrected[1, 0]
    np.testing.assert_array_equal(correct_changes(x, changes, x[:0], changes[:0]), changes)
    with pytest.raises(ValueError):
        correct_changes(x, changes, x, changes[:2])


def test_pair_diversity_ties_and_fallback():
    x = np.array([[[0., .6]], [[0., .59]], [[0., -.4]]])
    changes = [[1., 1.], [1., .9], [.85, 0.]]
    assert nominate_pair(REQUEST, x, changes) == (1, 2)
    assert nominate_pair(REQUEST, x[:2], changes[:2]) == (1, 0)
    with pytest.raises(ValueError):
        nominate_pair(REQUEST, x, changes[:1])


def test_equal_means_do_not_hide_local_shortfalls():
    from honf_inverse_core.assembly.checked_design import FieldRequest

    safety = RelocationRequest(np.eye(3)[[0, 2]], (False,), 1.)
    profile = FieldRequest(np.eye(3)[:2], [1., 2.], safety)
    values = [[0., 0., 0.], [2., 1., 0.], [1., 2., -1.1]]
    result = review(profile, values)
    np.testing.assert_allclose(result.distances, [1., 1. / np.sqrt(5.), .1])
    assert result.closest == 2 and result.protected == 1 and not result.passed
    partial = FieldRequest(np.eye(3)[:2], [1., 0.], safety)
    assert not partial.residuals([1., -3., 0.]).any()
    with pytest.raises(ValueError):
        FieldRequest(np.eye(3)[:2], [0., 0.], safety)


def test_field_swap_changes_nomination_without_changing_forecasts():
    from honf_inverse_core.assembly.checked_design import FieldRequest, proposal_order

    safety = RelocationRequest(np.eye(3)[[0, 2]], (False,), 1.)
    left = FieldRequest(np.eye(3)[:2], [1., 0.], safety)
    right = FieldRequest(np.eye(3)[:2], [0., 1.], safety)
    changes = np.array([[1., 0., 0.], [.5, .5, 0.], [0., 1., 0.]])
    moves = np.array([[[-.5, 0.]], [[.1, .2]], [[.5, 0.]]])
    assert nominate_pair(left, moves, changes) == (0, 1)
    assert nominate_pair(right, moves, changes) == (2, 1)
    np.testing.assert_array_equal(proposal_order(right, changes), [2, 1, 0])

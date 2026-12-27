from honf_inverse_core.assembly.field_competition import OfferHistory, correction_places


def test_finite_order_retains_untried_actions_by_context():
    history = OfferHistory()
    first = ('native_layout', 'residual')
    history.record(first, [{'probe_index': 7}, {'probe_index': 2}, {'origin': 'free'}])
    assert history.untried(first, (7, 2, 5, 6), 3) == [5, 6]
    assert history.untried(('other', 'residual'), (7, 2, 5, 6), 2) == [7, 2]
    assert history.untried(('native_layout', 'new'), (7, 2, 5, 6), 2) == [7, 2]


def test_correction_places_allow_zero_one_or_two_continuous_offers():
    ids = ['probe1', 'probe2', 'generator1', 'generator2']
    for order in ((0, 1, 2, 3), (0, 2, 1, 3), (2, 3, 0, 1)):
        assert correction_places(order, ids, 2) == list(order[:2])
    assert correction_places(range(4), [None, 'same', 'same', None], 2) == [1]

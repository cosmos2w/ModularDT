"""Check where an independent Thermal search pays for its first predictions."""

from unittest.mock import Mock

import pytest

from channelthermal.inverse import field_feedback as feedback


@pytest.mark.parametrize("policy", feedback.POLICIES)
def test_search_starts_with_fresh_predictions(monkeypatch, policy):
    generator, linear = Mock(), Mock()
    service = feedback.ThermalFeedbackService(generator, linear, None, None, None)
    counts = []

    def at_start(*args, **kwargs):
        counts.append((generator.clear_cache.call_count, linear.clear_cache.call_count))

    monkeypatch.setattr(feedback, "run_field_feedback", at_start)
    for _ in range(2):
        service.run(None, None, None, object(), policy, 0, None)

    if policy == feedback.BLIND:
        assert counts == [(0, 0), (0, 0)]
    elif policy == feedback.LINEAR:
        assert counts == [(0, 1), (0, 2)]
    else:
        assert counts == [(1, 0), (2, 0)]

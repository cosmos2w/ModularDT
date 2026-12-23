"""Private tests of ordering, separate from locating or drawing an acceptable edit."""

import numpy as np

from .field_multi_request import matched_order, order_metrics


def relative_mass_scores(frequencies, base):
    """Express an observed positive/negative frequency contrast per unit of prior mass.

    Keep missing and outside draws in the denominator of the frequencies. The
    score of an unoccupied action is zero. Two unoccupied actions therefore tie.
    """
    observed = np.asarray(frequencies, dtype=float)
    mass = np.asarray(base, dtype=float)
    if observed.shape != (2, len(mass)) or mass.ndim != 1:
        raise ValueError("Expected two orientations of a common action list")
    if (not np.isfinite(observed).all() or not np.isfinite(mass).all() or np.any(mass <= 0)
            or np.any(observed < 0) or np.any(observed.sum(-1) > 1 + 1e-7)
            or not np.isclose(mass.sum(), 1, atol=1e-7, rtol=0)):
        raise ValueError("Expected a positive normalized prior and valid subprobabilities")
    return (observed[0] - observed[1]) / mass


def order_transfer(reference, truth, predicted, *, predicted_reference=None):
    """Score retained and changed physical dyads. Never infer an order from an abstention.

    Supplying only a prediction for the new request tests its order relative
    to known labels. With a predicted reference, credit requires both orders.
    A tie gives half credit on a single order and no credit for a joint decision.
    """
    retained, switched = matched_order(truth, reference)
    comparisons = retained + switched
    if predicted_reference is not None:
        result = {}
        for key in comparisons:
            if key in predicted_reference and key in predicted:
                agreement = min(reference[key] * predicted_reference[key], truth[key] * predicted[key])
                result[key] = agreement * truth[key]
        predicted = result
    measured = order_metrics({key: truth[key] for key in comparisons}, predicted,
                             retained=retained, switched=switched)
    if not (retained and switched):
        measured["both"] = None
    return dict(measured, retained_count=len(retained), switched_count=len(switched),
                ties=sum(predicted.get(key) == 0 for key in comparisons))

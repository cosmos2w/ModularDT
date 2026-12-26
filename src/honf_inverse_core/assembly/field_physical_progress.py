"""Train on the predicted progress of integrated edits with a frozen decoder."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import softplus

from .field_feasibility import ReplayRollouts
from .field_finite_score import packet_sites, score_request
from .joint_network import FLOW_EVALUATIONS


PROGRESS_LOSS = 'physical_progress'
PROGRESS_WEIGHT = .05
PROGRESS_COLUMNS = tuple(dict(name='progress_' + name, dtype=dtype, unit=unit, meaning=meaning)
                         for name, dtype, unit, meaning in (
    ('rollouts', 'int', 'count', 'Integrated terminal proposals across both requests'),
    ('velocity_evaluations', 'int', 'count', 'Additional eight-stage evaluations counted per proposal'),
    ('legal_pairs', 'int', 'count', 'Pairs of terminal proposals passing physical geometry validation'),
    ('supported_pairs', 'int', 'count', 'Legal pairs with common support for both requests'),
    ('confidence_mass', 'float', 'dimensionless', 'Inherited confidence across all scheduled rollout pairs'),
    ('supported_confidence_mass', 'float', 'dimensionless', 'Inherited confidence with common physical support'),
))
PROGRESS_EXPOSURE = np.dtype([
    ('epoch', '<i4'), ('source', '<i4'), ('request', '<i4', (2,)), ('slot_visit', '<i4'),
    ('confidence', '<f8'), ('weak', '?'), ('legal', '?', (2,)), ('supported', '?'),
    ('edit_scale', '<i2', (2,)), ('score', '<f8', (2, 2)),
])


@dataclass(frozen=True)
class ProgressEvaluation:
    loss_sum: torch.Tensor
    visits: int
    statistics: dict
    exposure: np.ndarray


def paired_progress_loss(scores):
    """Rows are requests and columns are actions. Stop the exchanged comparison gradient."""
    own = scores.diagonal(dim1=-2, dim2=-1)
    exchanged = scores.flip(-1).diagonal(dim1=-2, dim2=-1).detach()
    return (-own + .25 * softplus(exchanged - own)).mean(-1)


class ReplayPhysicalProgress(ReplayRollouts):
    columns = PROGRESS_COLUMNS

    def __init__(self, weight, slots, *, measure_scale, scale_classes):
        super().__init__(weight, slots)
        self.measure_scale = measure_scale
        self.definition.update(
            utility='Negative clipped maximum hard deficit, mean guard damage, and mean spatial residual.',
            train_gradient='Differentiate through both integrated motions and the frozen decoder with respect to '
                           'the realized edits. Stop gradients through the exchanged outcome.',
            support='Both proposals must be geometrically legal, inside the binding response domain and '
                    'supply common physical support for both assigned requests.',
            exposure=dict(dtype=PROGRESS_EXPOSURE.descr, scale_classes=scale_classes,
                          score='Rows are requests and columns are initial action outcomes. Missing score is NaN.'),
        )

    def evaluate(self, model, context, sample, selected, *, sampler, monitor, epoch):
        packets = sample.batch.conditions['finite_packets']
        rows = np.zeros(len(selected), dtype=PROGRESS_EXPOSURE)
        rows['score'] = np.nan
        rows['edit_scale'] = -1
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.weight > 0.):
            final = self.integrate(model, context, sample, selected, sampler=sampler, monitor=monitor)
            confidence = sample.batch.weight[selected]
            confidence_cpu = confidence.detach().cpu().numpy()
            loss = final.sum() * 0.
            for local, slot in enumerate(selected):
                left, right = packets[2 * slot:2 * slot + 2]
                source = left.source
                question = sample.questions[slot]
                row = rows[local]
                row['epoch'], row['source'] = epoch, question.source
                row['request'] = question.pair.request_indices
                row['slot_visit'] = sample.slot_visits[slot]
                row['confidence'], row['weak'] = confidence_cpu[local], question.pair.weak
                motions = left.motion_map.realize(final[2 * local:2 * local + 2, :len(source.free)])
                row['legal'] = motions.legal
                row['edit_scale'] = self.measure_scale(left.motion_map, motions.physical)
                if not motions.legal.all():
                    continue
                sites = np.union1d(packet_sites(left), packet_sites(right))
                common = left.motion_map.site_support(motions, sites).all(axis=0)
                support = np.broadcast_to(common, (2, len(common))).copy()
                prediction = model.probe_reader.predict(model.response, model.frozen_decoder, source, sites,
                                                        motions.actions)
                left_score = score_request(left, sites, prediction, support)
                right_score = score_request(right, sites, prediction, support)
                row['supported'] = bool((left_score.available & right_score.available).all())
                if row['supported']:
                    scores = torch.stack((left_score.utility, right_score.utility))
                    row['score'] = scores.detach().cpu().numpy()
                    loss = loss + confidence[local] * paired_progress_loss(scores)
        stats = dict(progress_rollouts=2 * len(selected),
                     progress_velocity_evaluations=2 * len(selected) * FLOW_EVALUATIONS,
                     progress_legal_pairs=int(rows['legal'].all(axis=1).sum()),
                     progress_supported_pairs=int(rows['supported'].sum()),
                     progress_confidence_mass=float(rows['confidence'].sum()),
                     progress_supported_confidence_mass=float(rows['confidence'][rows['supported']].sum()))
        return ProgressEvaluation(loss, len(selected), stats, rows)

"""Fit matched finite field residuals on co-observed Thermal movements."""

from collections import Counter
from dataclasses import dataclass
from functools import partial
from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.field_effect_batch import stack_effect_sites
from honf_inverse_core.assembly.field_effects import FiniteEffectEncoder, FiniteEffectDecoder, RESIDUAL_RESPONSE_SCHEMA
from honf_inverse_core.assembly.field_residual import ResidualBatch, residual_losses, residual_terms
from honf_inverse_core.assembly.multiregion_fit import _fit_epoch, fit_multiregion, resolved_configuration
from honf_inverse_core.assembly.multiregion_recording import plot_and_link, recording_definitions
from honf_runtime.reproducibility import seed_all


@dataclass
class PhysicalAlternatives:
    """One aligned table per source and fidelity, in standardized field and motion units."""

    actions: np.ndarray
    base: np.ndarray
    observations: np.ndarray
    valid: np.ndarray
    ordinary: tuple
    weak_effect: tuple = ()
    triplet: tuple = ()
    allowance: np.ndarray | None = None

    def select(self, epoch, source):
        if not self.ordinary:
            return (), 'missing'
        if self.triplet and (epoch + source) % 5 == 0:
            return self.triplet, 'triplet'
        # Alternation excludes visits assigned to true, composable triplets.
        step = epoch + source
        if self.triplet:
            step -= step // 5
        if self.weak_effect and step % 2:
            return self.weak_effect[(step // 2) % len(self.weak_effect)], 'weak_effect'
        return self.ordinary[(step // (2 if self.weak_effect else 1)) % len(self.ordinary)], 'ordinary'


class ResidualData:
    """Keep the original 351 scheduled positions. Protected positions carry no training labels."""

    def __init__(self, data, records, metadata, *, technical_sources=None):
        self.data, self.records = data, records
        self.normalization = data.normalization
        self.train = data.train if technical_sources is None else tuple(technical_sources)
        self.monitors = data.monitors if technical_sources is None else data.monitors[:2]
        self.provider = dict(metadata, training_positions=list(map(int, self.train)),
                             monitor_positions=list(map(int, self.monitors)))
        self.totals = Counter()
        self.counts = Counter()

    def size(self, split):
        return len(self.train) if split == 'training' else len(self.monitors) if split == 'monitoring' else 0

    def state_dict(self):
        return dict(counts=dict(self.totals))

    def load_state_dict(self, state):
        self.totals = Counter(state['counts'])

    def batch(self, split, indices, *, epoch, device):
        training = split == 'training'
        roster = self.train if training else self.monitors
        sources = [roster[int(index)] for index in indices]
        # Mask protected slots before reading any physical observation for a training batch.
        live = [k for k, i in enumerate(sources) if (split, i, 'measured') in self.records or (split, i, 'weak') in self.records]
        chosen = [sources[k] for k in live]
        if not chosen:
            return len(sources), live, {}
        scenes = [self.data._prepared(i) for i in chosen]
        selections = [self.data._sites(scene.observation, i, 'measured', epoch if training else 601,
                                       monitor=not training) for scene, i in zip(scenes, chosen, strict=True)]
        sites = stack_effect_sites(scenes, [s.indices for s in selections], device,
                                   receiver_value_dim=self.data.projected_width)
        count, members, axes = sites.free.shape
        _, queries, fields = sites.standard.shape
        quadrature = np.zeros((count, queries), 'f')
        operators = np.zeros((count, len(selections[0].operators), queries), 'f')
        for k, selection in enumerate(selections):
            quadrature[k, :len(selection.indices)] = selection.quadrature
            operators[k, :, :len(selection.indices)] = selection.operators

        def tensor(values):
            return torch.as_tensor(values, device=device)

        weights, rows = tensor(quadrature), tensor(operators)
        result = {}
        for fidelity in ('measured', 'weak'):
            actions = np.zeros((count, 3, members, axes), 'f')
            base = np.zeros((count, 3, queries, fields), 'f')
            targets, valid = np.zeros_like(base), np.zeros_like(base, dtype=bool)
            joint, floor = np.zeros(count, bool), np.zeros((count, 3, fields), 'f')
            for k, source in enumerate(chosen):
                entry = self.records.get((split, source, fidelity))
                if entry is None:
                    continue
                group, label = entry.select(epoch, source)
                if not group:
                    continue
                indices = np.asarray(group)
                q = selections[k].indices
                idx = indices[:, None], q
                loc = k, slice(len(group)), slice(len(q))
                actions[k, :len(group), :entry.actions.shape[1]] = entry.actions[indices]
                base[loc] = entry.base[idx]
                targets[loc] = entry.observations[idx]
                valid[loc] = entry.valid[idx] & scenes[k].observation.valid[q]
                joint[k] = label == 'triplet'
                if fidelity == 'weak':
                    if entry.allowance is None:
                        raise ValueError("Weak differences require out-of-fold uncertainty")
                    floor[k, :len(group)] = entry.allowance[indices]
                if training:
                    self.counts[f'{fidelity}_actions'] += len(group)
                    self.counts[f'{fidelity}_{label}_visits'] += 1
            result[fidelity] = ResidualBatch(sites, tensor(actions), tensor(base), tensor(targets), tensor(valid),
                                             weights, rows, tensor(joint), tensor(floor) if fidelity == 'weak' else None)
        return len(sources), live, result


def _objective(data, model, batch):
    size, indices, records = batch
    if not records:
        zero = next(model.parameters()).sum().expand(size) * 0.
        return {key: (zero, torch.zeros_like(zero, dtype=torch.bool)) for key in residual_terms()}
    encoder, decoder = model['encoder'], model['decoder']
    features = encoder(records['measured'].sites)
    result = {}
    for fidelity, view in records.items():
        estimate = decoder(encoder, view.sites, view.actions, features=features)
        if model.training:
            def record(gradient, name=fidelity):
                data.counts[f'{name}_actions_with_gradient'] += int(gradient.ne(0.).any((2, 3)).sum())
            estimate.register_hook(record)
        for name, (values, valid) in residual_losses(estimate, view).items():
            loss = values.new_zeros(size)
            mask = valid.new_zeros(size)
            loss[indices], mask[indices] = values, valid
            result[f'{fidelity}_{name}'] = loss, mask
    return result


COUNTERS = tuple(f'{fidelity}_{key}' for fidelity in ('measured', 'weak')
                 for key in ('actions', 'actions_with_gradient', 'ordinary_visits', 'weak_effect_visits')) + (
                     'measured_triplet_visits',)


def _epoch(model, objective, data, split, **kwargs):
    start = perf_counter()
    data.counts.clear()
    row, gradients = _fit_epoch(model, objective, data, split, **kwargs)
    if split == 'training':
        data.totals.update(data.counts)
        row.update({name: data.counts[name] for name in COUNTERS}, training_seconds=perf_counter() - start)
    return row, gradients


def fit_residual(data, *, name, device, stop, resume=False, technical=False, started=None):
    """One seed, identical head initialization and a single continuous schedule for both treatments."""
    source = data.data
    seed_all(source.recipe.seed)
    sites = stack_effect_sites([source._prepared(data.train[0])], [np.arange(4)], 'cpu',
                               receiver_value_dim=source.projected_width)
    encoder = FiniteEffectEncoder.from_sites(sites, width=32)
    decoder = FiniteEffectDecoder(encoder.width, sites.free.shape[-1])
    model = torch.nn.ModuleDict({'encoder': encoder, 'decoder': decoder}).to(device)
    config = resolved_configuration(configuration=name, seed=source.recipe.seed, bank=source.provider['bank'],
                                    dimensions=encoder.dimensions, technical=technical,
                                    parents=dict(observer=source.capture.teacher, physical_view=True,
                                                 relation_treatment=source.recipe.relation,
                                                 potential=data.provider['potential']))
    config.update(total_epochs=600, review_epochs=[100, 300, 600], batch_size=16, technical_limit=2)
    config['schedule'].update(schedule_epochs=600, peak_lr=.001, final_lr=.0001)
    terms = residual_terms()
    definitions = recording_definitions(terms.items())
    definitions.update(fixed_base_denominator=True,
                       training_reduction='Mean over scheduled FIT positions, unavailable and protected slots masked to zero',
                       validation_reduction='Same loss over the fixed FIT monitor positions, unavailable terms zero',
                       selection='Monitor minimum for inspection only. Use raw terminal weights.')
    for section in ('training_columns', 'validation_columns'):
        for column in definitions[section]:
            if column['name'] in terms:
                column['meaning'] = column['meaning'].replace('eligible bases', 'scheduled positions')
    definitions['training_columns'].extend(dict(name=k, dtype='int', unit='count', meaning=k.replace('_', ' '))
                                           for k in COUNTERS)
    definitions['training_columns'].append(dict(name='training_seconds', dtype='float', unit='s',
                                               meaning='Batch preparation, forward, backward and updates'))
    return fit_multiregion(model, partial(_objective, data), data, terms=terms, config=config, run=source.run,
                           stop_after=stop, resume=resume, process_started=started, epoch_fn=_epoch,
                           definitions=definitions, checkpoint_schema=RESIDUAL_RESPONSE_SCHEMA,
                           plotter=partial(plot_and_link, exposed_fit=True, monitor_label='Fixed FIT monitor'))

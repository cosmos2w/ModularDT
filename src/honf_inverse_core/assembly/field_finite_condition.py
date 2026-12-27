"""Prepare signed physical probe features once for a fixed observation and chart."""

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from time import perf_counter, time_ns

import numpy as np
import torch
from torch import nn

from .field_effect_batch import stack_effect_sites
from .field_finite_motion import PROBE_LANES, FiniteMotions, finite_motions
from .field_finite_score import Compatibility, FEATURE_COUNT, SIGNED_FEATURE_PERMUTATION, packet_sites, score_request
from .inventory_network import mlp


SITE_CHUNK = 128
ACTION_CHUNK = 16
PROBE_CACHE_BYTES = 2 * 1024 ** 3
SCORE_CACHE_LIMIT = 16_384
READER_WORK = (
    'finite_probe_slots', 'finite_probe_unique_actions', 'finite_probe_available_slots',
    'finite_probe_score_hits', 'finite_probe_score_misses', 'finite_probe_parent_hits', 'finite_probe_parent_misses',
    'finite_probe_block_hits', 'finite_probe_block_misses', 'finite_probe_parent_evictions', 'finite_probe_score_evictions',
    'finite_probe_sites_requested', 'finite_probe_action_site_pairs_requested',
    'finite_probe_sites_computed', 'finite_probe_decoder_calls', 'finite_probe_action_site_pairs',
    'finite_preparation_seconds',
)


@dataclass(frozen=True)
class CandidateTable:
    """One entry per distinct realized motion, ordered only on supported actions."""

    motions: FiniteMotions
    scores: Compatibility
    order: np.ndarray
    work: dict
    changes: torch.Tensor | None = None


class ProbeFields:
    """Detached physical fields, shared across requests at an unchanged parent."""

    def __init__(self, packet):
        source, self.motion_map = packet.source, packet.motion_map
        self.motions = finite_motions(source, self.motion_map)
        self.blocks = {}
        self.buffer_bytes = self.motions.buffer_bytes


class FiniteProbeReader:
    """Chunk the actual response computation, keeping training state out of the cache."""

    def __init__(self, *, site_chunk=SITE_CHUNK, action_chunk=ACTION_CHUNK, cache_bytes=PROBE_CACHE_BYTES,
                 compact=False, retain_catalogue=False):
        if min(site_chunk, action_chunk) < 1:
            raise ValueError('Finite response chunks must be positive')
        if not isinstance(cache_bytes, int) or cache_bytes < 0:
            raise ValueError('Finite probe cache capacity must be a nonnegative byte count')
        self.compact = compact
        self.retain_catalogue = retain_catalogue
        self.last_catalogue = None
        self.site_chunk = site_chunk
        self.action_chunk = action_chunk
        self.cache_bytes = cache_bytes
        # A large training working set revisits many requests at the same
        # parent. Preserve the small public allocation, then devote up to
        # one third of additional memory to avoiding repeated contractions.
        self.score_capacity = max(cache_bytes // 8, (cache_bytes - PROBE_CACHE_BYTES) // 3)
        self.score_limit = max(SCORE_CACHE_LIMIT, self.score_capacity // (32 * 1024))
        self.field_capacity = cache_bytes - self.score_capacity
        self._fields = OrderedDict()
        self._scores = OrderedDict()
        self._field_bytes = 0
        self._score_bytes = 0
        self._stages = None
        self._stage = None
        self._stage_started = None
        self.last_work = {}

    def clear_cache(self):
        """Discard derived fields and request scores between independent searches."""
        self.last_catalogue = None
        self._fields.clear()
        self._scores.clear()
        self._field_bytes = self._score_bytes = 0

    def cache_occupancy(self):
        return dict(field_cache_bytes=self._field_bytes, score_cache_bytes=self._score_bytes,
                    resident_parent_charts=len(self._fields), resident_request_scores=len(self._scores))

    @contextmanager
    def record_work(self, path, *, epoch, partition, stage):
        """Append process-local work by stage, outside the checkpoint and scientific histories."""
        started = time_ns()
        self._stages = {}
        self.set_stage(stage)
        complete = False
        try:
            yield
            complete = True
        finally:
            self._stage['host_wall_seconds'] += perf_counter() - self._stage_started
            with path.open('a', encoding='utf-8') as stream:
                for name, totals in self._stages.items():
                    record = dict(pid=os.getpid(), started_ns=started, epoch=epoch, partition=partition,
                                  stage=name, complete=complete, cache_limit_bytes=self.cache_bytes, **totals)
                    stream.write(json.dumps(record, allow_nan=False) + '\n')
            self._stages = self._stage = self._stage_started = None

    def set_stage(self, stage):
        if self._stages is not None:
            now = perf_counter()
            if self._stage is not None:
                self._stage['host_wall_seconds'] += now - self._stage_started
            if stage not in self._stages:
                self._stages[stage] = dict.fromkeys(READER_WORK, 0)
                self._stages[stage].update(encode_calls=0, progress_response_sites=0, progress_response_action_site_pairs=0,
                                           progress_response_decoder_calls=0, progress_response_dispatch_seconds=0.,
                                           host_wall_seconds=0., **self.cache_occupancy())
            self._stage = self._stages[stage]
            self._stage_started = now

    def _reserve_fields(self, key, extra, work):
        """Admit new buffers without evicting the scene currently being prepared."""
        existing = self._fields.get(key)
        if (0 if existing is None else existing.buffer_bytes) + extra > self.field_capacity:
            return False
        while self._field_bytes + extra > self.field_capacity:
            _, dropped = self._fields.popitem(last=False)
            self._field_bytes -= dropped.buffer_bytes
            work['finite_probe_parent_evictions'] += 1
        return True

    def _parent(self, key, packet, work):
        if key in self._fields:
            work['finite_probe_parent_hits'] += 1
            self._fields.move_to_end(key)
            return self._fields[key]
        work['finite_probe_parent_misses'] += 1
        parent = ProbeFields(packet)
        if self.field_capacity and self._reserve_fields(key, parent.buffer_bytes, work):
            self._fields[key] = parent
            self._field_bytes += parent.buffer_bytes
        return parent

    def predict(self, encoder, decoder, source, sites, actions, *, parts=False, work=None):
        """Reuse physical state factors across actions at each group of sites."""
        progress = self._stage if work is None else None
        started = perf_counter() if progress is not None else None
        device = encoder.axis_identity.device
        actions = actions.to(dtype=encoder.axis_identity.dtype, device=device)
        count = len(actions)
        if not count or not len(sites):
            shape = (count, len(sites), source.standard.shape[-1])
            return actions.new_zeros((2, *shape) if parts else shape)
        outputs = []
        decoder_calls = 0
        for start in range(0, len(sites), self.site_chunk):
            site_chunk = sites[start:start + self.site_chunk]
            batch = stack_effect_sites([source], [site_chunk], device, physical=True,
                                       receiver_value_dim=0 if encoder.value is None else encoder.value.in_features)
            features = encoder(batch)
            blocks = []
            for action_chunk in actions.split(self.action_chunk):
                result = decoder(encoder, batch, action_chunk[None], features=features, return_parts=parts)
                blocks.append(torch.stack((result[0][0], result[2][0])) if parts else result[0])
            outputs.append(torch.cat(blocks, dim=1 if parts else 0))
            decoder_calls += len(blocks)
        result = torch.cat(outputs, dim=-2)
        if work is not None:
            work['finite_probe_decoder_calls'] += decoder_calls
            work['finite_probe_action_site_pairs'] += count * len(sites)
        if progress is not None:
            progress['progress_response_sites'] += len(sites)
            progress['progress_response_action_site_pairs'] += count * len(sites)
            progress['progress_response_decoder_calls'] += decoder_calls
            progress['progress_response_dispatch_seconds'] += perf_counter() - started
        return result

    def _block(self, encoder, decoder, packet, parent, key, block, start, stop, work, *, sites=None):
        if block in parent.blocks:
            work['finite_probe_block_hits'] += 1
            return parent.blocks[block]
        work['finite_probe_block_misses'] += 1
        addressed = np.arange(start, stop) if sites is None else sites
        prediction = self.predict(encoder, decoder, packet.source, addressed, parent.motions.realized.actions,
                                  parts=True, work=work).cpu().numpy()
        work['finite_probe_sites_computed'] += len(addressed)
        if key in self._fields and self._reserve_fields(key, prediction.nbytes, work):
            parent.blocks[block] = prediction
            parent.buffer_bytes += prediction.nbytes
            self._field_bytes += prediction.nbytes
        return prediction

    def _save_score(self, key, packet, values, motions, sites, work):
        # Account the shared motion buffers once per cached score. This bounds
        # detached numeric storage even after the corresponding parent is evicted.
        size = values.nbytes + motions.buffer_bytes
        if not self.score_capacity or size > self.score_capacity:
            return
        while self._score_bytes + size > self.score_capacity or len(self._scores) >= self.score_limit:
            _, (_, _, _, _, _, old_size) = self._scores.popitem(last=False)
            self._score_bytes -= old_size
            work['finite_probe_score_evictions'] += 1
        self._scores[key] = packet.request, packet.motion_map, values, motions, sites, size
        self._score_bytes += size

    @torch.no_grad()
    def _read(self, encoder, decoder, packet, work, *, ranking=False):
        parameters = encoder.axis_identity
        key = packet.source, id(packet.motion_map), parameters.device, parameters.dtype
        score_key = (*key, id(packet.request))
        if not ranking and score_key in self._scores:
            work['finite_probe_score_hits'] += 1
            self._scores.move_to_end(score_key)
            if key in self._fields:
                self._fields.move_to_end(key)
            _, _, row_values, motions, count_sites, _ = self._scores[score_key]
            work['finite_probe_sites_requested'] += count_sites
            work['finite_probe_action_site_pairs_requested'] += count_sites * len(motions.realized.actions)
            return row_values, motions
        work['finite_probe_score_misses'] += 1
        parent = self._parent(key, packet, work)
        motions = parent.motions
        sites = packet_sites(packet)
        actions = len(motions.realized.actions)
        work['finite_probe_sites_requested'] += len(sites)
        work['finite_probe_action_site_pairs_requested'] += len(sites) * actions
        total_sites, fields = packet.source.standard.shape
        requested = np.empty((2, actions, len(sites), fields), dtype=np.float32)
        if actions and self.compact:
            # Sorted packet sites give the same chunks regardless of earlier queries.
            for start in range(0, len(sites), self.site_chunk):
                block_sites = sites[start:start + self.site_chunk]
                stop = start + len(block_sites)
                requested[:, :, start:stop] = self._block(
                    encoder, decoder, packet, parent, key, block_sites.tobytes(), start, stop, work, sites=block_sites)
        elif actions:
            # Native site addresses define the chunks, independently of row
            # support and cache warmth. Keep GEMM shapes identical on resume.
            blocks = np.unique(sites // self.site_chunk)
            for block in blocks:
                start = block * self.site_chunk
                stop = min(start + self.site_chunk, total_sites)
                first, last = np.searchsorted(sites, (start, stop))
                prediction = self._block(encoder, decoder, packet, parent, key, block, start, stop, work)
                requested[:, :, first:last] = prediction[:, :, sites[first:last] - start]
        changes, coupled = torch.from_numpy(requested)
        support = parent.motion_map.site_support(motions.realized, sites)
        compatibility = score_request(packet, sites, changes, support, coupled=coupled)
        if ranking:
            return compatibility, motions
        scores = compatibility.rows.numpy()
        count = len(motions.index)
        values = np.zeros((len(packet.rows), count, FEATURE_COUNT + 3), dtype=np.float32)
        live = motions.index >= 0
        values[:, live, :FEATURE_COUNT] = scores[motions.index[live]].transpose(1, 0, 2)
        values[:, :, FEATURE_COUNT] = motions.amplitude
        values[:, live, FEATURE_COUNT + 1] = np.linalg.norm(
            motions.realized.actions[motions.index[live]].numpy().reshape(live.sum(), -1), axis=-1,
        ) if live.any() else 0.
        values[:, :, FEATURE_COUNT + 2] = motions.repeated
        self._save_score(score_key, packet, values, motions, len(sites), work)
        return values, motions

    def candidate_table(self, encoder, decoder, packet, *, forecast=None):
        """Rank the same distinct legal actions using their full request scores."""
        started = perf_counter()
        work = dict.fromkeys(READER_WORK, 0)
        if forecast is None:
            scores, motions = self._read(encoder, decoder, packet, work, ranking=True)
        else:
            parameters = encoder.axis_identity
            key = packet.source, id(packet.motion_map), parameters.device, parameters.dtype
            parent = self._parent(key, packet, work)
            motions = parent.motions
            sites = packet_sites(packet)
            count = len(motions.realized.actions)
            support = parent.motion_map.site_support(motions.realized, sites)
            changes = forecast(motions.realized.physical, sites)
            scores = score_request(packet, sites, changes, support)
            work.update(finite_probe_sites_requested=len(sites), finite_probe_sites_computed=len(sites),
                        finite_probe_action_site_pairs_requested=count * len(sites),
                        finite_probe_action_site_pairs=(count + 1) * len(sites),
                        potential_layouts=count + 1)
        utility = scores.utility.numpy()
        eligible = np.flatnonzero(scores.available.numpy() & np.isfinite(utility))
        order = eligible[np.argsort(-utility[eligible], kind='stable')]
        work.update(finite_probe_slots=len(motions.index), finite_probe_unique_actions=len(utility),
                    finite_probe_available_slots=len(eligible), finite_preparation_seconds=perf_counter() - started)
        self.last_work = work
        return CandidateTable(motions, scores, order, work, None if forecast is None else changes)

    def rank_probes(self, encoder, decoder, packet):
        table = self.candidate_table(encoder, decoder, packet)
        return table.motions.realized, table.order, table.scores.utility.numpy()

    def read(self, encoder, decoder, packets, *, owners, rows, device, include_actions=False):
        started = perf_counter()
        work = dict.fromkeys(READER_WORK, 0)
        items = [self._read(encoder, decoder, packet, work) for packet in packets]
        if self.retain_catalogue:
            self.last_catalogue = tuple(probes.realized.physical for _, probes in items)
        width = max(1, *(len(probes.index) for _, probes in items))
        axes = packets[0].source.free.shape[-1]
        conditions = np.zeros((len(items), rows, width, FEATURE_COUNT + 3), dtype=np.float32)
        share = np.zeros((len(items), width, owners, axes), dtype=np.float32)
        lanes = np.zeros(share.shape, dtype=np.int64)
        if include_actions:
            actions = np.zeros_like(share)
            valid = np.zeros((len(items), width), dtype=bool)
        states = set()
        for i, (values, probes) in enumerate(items):
            count, members = probes.share.shape[:2]
            conditions[i, :len(values), :count] = values
            share[i, :count, :members] = probes.share
            lanes[i, :count, :members] = probes.lane
            if include_actions:
                # Duplicate chart views must not multiply the probability of one edit.
                keep = np.flatnonzero((probes.index >= 0) & ~probes.repeated
                                      & values[:, :, FEATURE_COUNT - 1].all(axis=0))
                actions[i, keep, :members] = probes.realized.actions[probes.index[keep]].numpy()
                valid[i, keep] = True
            state = packets[i].source, id(packets[i].motion_map)
            if state not in states:
                states.add(state)
                work['finite_probe_slots'] += count
                work['finite_probe_unique_actions'] += len(probes.realized.actions)
            work['finite_probe_available_slots'] += int(values[:, :, FEATURE_COUNT - 1].any(axis=0).sum())
        arrays = (conditions, share, lanes)
        if include_actions:
            arrays += (actions, valid)
        result = tuple(torch.as_tensor(value, device=device) for value in arrays)
        work['finite_preparation_seconds'] = perf_counter() - started
        self.last_work = work
        if self._stage is not None:
            self._stage['encode_calls'] += 1
            for name, value in work.items():
                self._stage[name] += value
            self._stage.update(self.cache_occupancy())
        return result


class FiniteCompatibilityMotion(nn.Module):
    """Pool physical rows and return own or group effects to participating axes."""

    width = 8
    output_width = PROBE_LANES * width

    def __init__(self):
        super().__init__()
        self.row = mlp(FEATURE_COUNT + 3, self.width, self.width)

    def forward(self, features, share, lanes, attention, *, permutation=False):
        if permutation:
            indices = (*SIGNED_FEATURE_PERMUTATION, *range(FEATURE_COUNT, features.shape[-1]))
            features = features[..., indices]
        row_features = self.row(features.asinh())
        members = torch.einsum('brm,brpw->bmpw', attention, row_features)
        outputs = []
        for lane in range(PROBE_LANES):
            weights = share * (lanes == lane)
            combined = torch.einsum('bpma,bmpw->bmaw', weights, members)
            outputs.append(combined / weights.sum(1).clamp_min(1.)[..., None])
        return torch.cat(outputs, dim=-1)

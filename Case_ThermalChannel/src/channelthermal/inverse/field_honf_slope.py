"""Use actual frozen Thermal scene differences as a finite response provider."""

from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.field_finite_score import packet_sites

from .field_interval import MissingSlopeSupport
from .field_verification import FACTORS


class FrozenHONFSlope:
    """Rebuild the public parent and every eligible child in one query convention.

    The returned tensor is indexed by physical probe, never by utility rank.
    Only the caller applies table.order. Ineligible positions have no response
    and are not part of the fit. No learned residual or R9 replacement is used.
    """

    def __init__(self, query, *, capture=None):
        self.query = query
        self.capture = capture

    @torch.no_grad()
    def __call__(self, parent, packet, table, work):
        started = perf_counter()
        sites = packet_sites(packet)
        source = parent.state
        chart = table.motions.realized
        origin = np.asarray(source['members'], float)
        if not np.array_equal(origin, packet.motion_map.binding.reference):
            raise ValueError("The secant chart belongs to another physical parent")
        scale = np.asarray(packet.source.field_scale)
        if np.any(scale[list(FACTORS)] <= 0) or not np.isfinite(scale[list(FACTORS)]).all():
            raise ValueError("Expected positive finite physical channel scales")
        indices = np.sort(np.asarray(table.order, dtype=np.int64))
        if len(indices) != len(np.unique(indices)) or np.any(indices < 0) or np.any(indices >= len(chart.physical)):
            raise ValueError("Expected distinct physical probe indices")
        required = np.zeros((len(sites), len(scale)), dtype=bool)
        for site, channel in packet.request.hard.required_factors:
            required[np.searchsorted(sites, site), channel] = True
        for preference in packet.request.preferences:
            required[np.searchsorted(sites, preference.sites), preference.factor] = True
        if np.any(required[:, [k for k in range(len(scale)) if k not in FACTORS]]):
            raise ValueError("Unsupported channel for a frozen Thermal slope")
        # Avoid duplicate reads while retaining the full physical index binding.
        layouts = [origin]
        positions = {origin.tobytes(): 0}
        inverse = []
        keys = [str(parent.read.identity) + '/parent']
        for index in indices:
            layout = np.asarray(chart.physical[index], float)
            token = layout.tobytes()
            if token not in positions:
                positions[token] = len(layouts)
                layouts.append(layout)
                keys.append(f'{parent.read.identity}/probe_{index}')
            inverse.append(positions[token])
        response = self.query.read(keys, layouts, [source['reynolds']] * len(layouts),
                                   [source['member_ids']] * len(layouts), sites)
        if not np.array_equal(response.sites, sites) or response.fields.shape != (len(layouts), *required.shape):
            raise ValueError("Frozen field sites or channel binding changed")
        valid = response.valid & np.isfinite(response.fields)
        original = parent.observation.values[sites]
        common = parent.observation.valid[sites] & valid[0] & np.isfinite(original)
        drift = np.abs((response.fields[0] - original)[:, FACTORS] / scale[list(FACTORS)])
        work.update(slope_model='Frozen_HONF_Difference', slope_work=response.work,
                    slope_timing=response.timing, eligible_probes=len(indices), unique_reads=len(layouts),
                    parent_max_error=float(np.max(drift[common[:, FACTORS]], initial=0.)))
        missing = np.any(required & ~valid, axis=(1, 2))
        missing[0] |= np.any(required & ~common)
        if np.any(missing):
            work.update(missing=[keys[k] for k in np.flatnonzero(missing)], slope_seconds=perf_counter()-started)
            raise MissingSlopeSupport(work)
        changes = np.zeros(tuple(table.changes.shape), dtype=np.float32)
        for index, location in zip(indices, inverse, strict=True):
            mask = common & valid[location]
            delta = response.fields[location].astype(float) - response.fields[0]
            selected = np.where(mask[:, FACTORS], delta[:, FACTORS], 0.)
            changes[index][:, FACTORS] = selected / scale[list(FACTORS)]
        if self.capture is not None:
            self.capture(indices, inverse, response)
        work['slope_seconds'] = perf_counter() - started
        return torch.from_numpy(changes)

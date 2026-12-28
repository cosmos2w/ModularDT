"""Run the common finite search from a prescribed Thermal state and a frozen reader."""
from functools import partial
from time import perf_counter

import numpy as np

from honf_inverse_core.assembly.finite_search import search

from .assembly_bank import DOMAIN
from .finite_request import CentroidAssessment, assessment, observation_weights
from .frozen_design import ThermalChart
from .spatial_conditions import legacy_functional


def _binding(reader, source, sites, material_id):
    # Native IDs specify the fixed 128 x 64 coordinates and factor permissions.
    # Attached rows use the native 64-point-per-axis local disk and its stencil.
    return (tuple(sorted(reader.identity.items())), reader.mode, reader.query.batch_size,
            "fp32_native_thermal_v1", tuple(sorted(DOMAIN.items())), tuple(source["member_ids"]),
            float(source["reynolds"]), tuple(sites), material_id)


def _layout(layout):
    return np.asarray(layout, dtype="<f8").tobytes()


def design(reader, source, request, *, ordinal, key, policy="organized", cache=None,
           checkpoint=None, material_id=None, increment=None):
    """Issue one request. Reuse only the caller's exactly aligned physical readings.

    The optional increment provider is for a separate controlled comparison.
    It replaces all child fields and must never share a field archive with a
    forward-only run. The root and organization still come from the reader.
    """
    start = perf_counter()
    if cache is None:
        cache = {}
    if increment is not None and cache:
        raise ValueError("A replacement increment requires a private empty archive")
    if cache.get("alternate"):
        raise ValueError("An alternate predictor cannot supply a frozen field archive")
    if increment is not None:
        cache["alternate"] = True
    fields = cache.setdefault("fields", {})
    paths = cache.setdefault("paths", {})
    if isinstance(request, CentroidAssessment):
        sites = sorted(t.site for t in legacy_functional("flow").terms)
        weights = dict.fromkeys(sites, 1. / len(sites))
        score = request
    else:
        weights = observation_weights(request)
        sites = sorted(weights)
        score = partial(assessment, request)
    chart = ThermalChart(source, sites)
    binding = _binding(reader, source, sites, material_id)
    origin = (binding, _layout(chart.root))
    work = dict(hits=0, path_hits=0, reads=0, dispatches=[], sites=sites, mode=reader.mode)

    def charge(kind, count):
        work["reads"] += count
        work["dispatches"].append(dict(kind=kind, count=count, work=reader.last_work, timing=reader.last_timing))

    mass = distances = None
    if policy != "coordinate":
        if origin not in paths:
            paths[origin] = reader.paths(source, sites, key=key + ":paths", material_id=material_id)
            charge("paths", 1)
        else:
            work["path_hits"] += 1
        mass, distances = reader.mass(paths[origin], weights)

    def observe(layouts):
        keys = [(binding, _layout(layout)) for layout in layouts]
        missing = [(k, layout) for k, layout in zip(keys, layouts, strict=True) if k not in fields]
        work["hits"] += len(keys) - len(missing)
        if missing:
            needed, physical = zip(*missing)
            if increment is not None and origin in fields:
                result = increment(source, physical, sites, fields[origin])
            else:
                result = reader.read(source, physical, sites,
                                     key=f"{key}:batch{len(work['dispatches'])}", material_id=material_id)
                charge("fields", len(missing))
            fields.update(zip(needed, result, strict=True))
        return [fields[k] for k in keys]

    setup = perf_counter() - start
    result = search(chart, observe, score, ordinal=ordinal, mass=mass, distances=distances,
                    policy=policy, checkpoint=checkpoint)
    work.update(setup_seconds=setup, seconds=perf_counter() - start, archive_entries=len(fields))
    for batch in result["rounds"]:
        batch["elapsed_seconds"] += setup
    return result, cache, work

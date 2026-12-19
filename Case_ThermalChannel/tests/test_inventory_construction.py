from collections import Counter

import h5py
import numpy as np

from channelthermal.inverse.inventory_construction import (
    _continuous,
    _sockets,
    _write_group,
    prepare_sources,
    read_layouts,
)
from channelthermal.inverse.inventory_geometry import RANGE, static_failures
from channelthermal.inverse.inventory_solver import physical_identity


def test_input_only_panels_use_disjoint_selected_family_ownership(tmp_path):
    manifest = prepare_sources(tmp_path)
    assert manifest == prepare_sources(tmp_path)
    panels, families = manifest["panels"], manifest["families"]
    fresh = panels["fresh_continuous"]["selected"]
    assert Counter(len(families[key]["members"]) for key in fresh) == {5: 6, 6: 18, 7: 6}
    assert set(panels["fit_continuous"]["selected"]).isdisjoint(fresh)
    assert set(fresh).isdisjoint(panels["fresh_continuous"]["remaining"])
    assert set(panels["familiar_probe"]["selected"]) <= set(panels["fit_continuous"]["selected"])
    assert len((tmp_path / "sources.jsonl").read_text().splitlines()) == 192


def test_mixed_count_family_round_trip_keeps_actual_lineage_and_fixed_controls(tmp_path):
    manifest = prepare_sources(tmp_path)
    family = next(
        family for family in manifest["families"].values()
        if family["role"] == "fit_continuous" and len(family["members"]) == 6 and any(family["survival_lock"])
    )
    start = np.asarray(family["members"])
    seen = {physical_identity(start, family["reynolds"], unordered=True)}
    layouts, _ = _continuous(family, "fit_continuous", manifest["seed"], seen)
    probes, _ = _continuous(family, "familiar_probe", manifest["seed"], seen)
    assert len(layouts) == 33 and len(probes) == 32 and len(seen) == 65
    assert Counter(len(layout.members) for layout in layouts) == {5: 8, 6: 17, 7: 8}
    path = tmp_path / "mixed.h5"
    with h5py.File(path, "w") as archive:
        _write_group(archive.create_group("fit_continuous"), layouts)
    reloaded = list(read_layouts(path, "fit_continuous"))
    for actual, disk in zip(layouts, reloaded, strict=True):
        assert disk.members.dtype == np.float64
        assert disk.physical_id == actual.physical_id and disk.member_ids == actual.member_ids
        np.testing.assert_array_equal(disk.members, actual.members)
        assert static_failures(disk.members, fixed_total=family["total_power"]) == ()
        for locked, ident in zip(family["survival_lock"], family["member_ids"], strict=True):
            assert not locked or ident in disk.member_ids
        for row, ident in enumerate(disk.member_ids):
            if ident in family["member_ids"]:
                parent = family["member_ids"].index(ident)
                np.testing.assert_array_equal(disk.members[row, ~disk.active[row]], start[parent, ~disk.active[row]])
    motions = [layout for layout in reloaded if layout.mechanism == "motion"]
    for local in motions[:2]:
        assert 0. < np.max(np.abs(local.members - start) / RANGE) <= .03
    births = [layout for layout in reloaded if layout.mechanism == "birth"]
    np.testing.assert_array_equal(births[0].active, births[1].active)
    assert births[0].member_ids[:-1] == births[1].member_ids[:-1]
    assert births[0].member_ids[-1] != births[1].member_ids[-1]


def test_socket_enumeration_is_exhaustive_and_power_is_determined(tmp_path):
    manifest = prepare_sources(tmp_path)
    ident = manifest["panels"]["fit_socket"]["selected"][0]
    family = manifest["families"][ident]
    seen = {physical_identity(family["members"], family["reynolds"], unordered=True)}
    layouts = _sockets(family, seen)
    assert len(layouts) == len(seen) == 29 and layouts[0].source_layout
    assert Counter(len(layout.members) for layout in layouts) == {5: 21, 6: 7, 7: 1}
    assert all(np.all(layout.members[:, 2] == family["total_power"] / len(layout.members)) for layout in layouts)

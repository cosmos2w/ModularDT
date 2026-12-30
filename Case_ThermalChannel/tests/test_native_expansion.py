"""Physical ownership, sampling balance, motion identities and external-link data views."""

import json

import h5py
import numpy as np
import pytest

from channelthermal.data import native_expansion
from channelthermal.data.coverage_sampling import (
    CELLS, CONDITIONS, DIAMETER, CenterHistory, coverage_views, descriptors,
    family_displacements, midranks, select_parents, stratify_training,
)
from channelthermal.inverse.inventory_geometry import static_failures


MEMBERS = np.array([[2., 2., 1.5], [4., 2., 1.5], [6., 2., 1.3], [8., 2., 1.0]])


def test_protected_ownership_is_per_layout_and_unordered():
    separate = [MEMBERS[:2], MEMBERS[2:]]
    nearby = MEMBERS[[0, 2]].copy()
    nearby[:, 0] += .01
    assert not CenterHistory(separate)(nearby)
    assert CenterHistory([MEMBERS[::-1]])(nearby)
    assert CenterHistory([MEMBERS[:1]])(nearby)
    nearby[:, 0] += .02
    assert not CenterHistory([MEMBERS])(nearby)


@pytest.mark.parametrize("kind", ["signed", "interaction"])
def test_family_steps_are_legal_fixed_load_and_parent_relative(kind):
    allowed = [0, 2]
    changes = family_displacements(MEMBERS, kind, np.random.default_rng(42), available=allowed)
    assert len(changes) == 3
    for delta in changes.values():
        moved = MEMBERS.copy()
        moved[:, :2] += delta
        assert not static_failures(moved)
        assert set(np.flatnonzero(delta.any(axis=1))) <= set(allowed)
    if kind == "signed":
        np.testing.assert_array_equal(-changes["minus"], changes["plus"])
        np.testing.assert_array_equal(changes["double"], 2 * changes["plus"])
        assert np.linalg.norm(changes["plus"]) == pytest.approx(.25 * DIAMETER)
    else:
        np.testing.assert_array_equal(changes["first"] + changes["second"], changes["joint"])
        assert not np.any(changes["first"].any(axis=1) & changes["second"].any(axis=1))
    assert not family_displacements(MEMBERS, kind, np.random.default_rng(42), conflicts=lambda _: True)
    assert not family_displacements(MEMBERS, kind, np.random.default_rng(42), available=[])


def test_stratification_keeps_rows_and_ties_before_heat_filter():
    # The lowest-load example is outside the new sampling range and repeats twice.
    small = MEMBERS.copy()
    small[1, 0] = 3.25
    small[:, 2] = .5
    large = np.vstack([MEMBERS, MEMBERS + [0., 2., 0.], [10., 4., 1.5]])
    cells, thresholds = stratify_training([MEMBERS, small, small, large])
    assert thresholds == [1.25, 2.]
    assert len(cells["small_close"]) == 2
    assert len(cells["small_separated"]) == 1
    assert descriptors(small)[6] == 2.
    np.testing.assert_array_equal(midranks([[0], [1], [1], [3]], [[1], [-1], [4]]), [[.5], [0.], [1.]])


def test_coverage_draw_and_balanced_substitution():
    original = {cell: np.array([[0.], [1.]]) for cell in CELLS}
    pool = {cell: [dict(ordinal=100 * j + i, features=[i / 12], cell=cell, reynolds=CONDITIONS[i % 3])
                   for i in range(12)] for j, cell in enumerate(CELLS)}
    parents = select_parents(pool, original, np.random.default_rng(5))
    assert len(set(p["ordinal"] for p in parents)) == len(parents) == 36
    for i, parent in enumerate(parents):
        parent["case_id"] = str(i)
        if i % 3 == 0:
            assert parent["draw"] == "uniform" and parent["reynolds"] == CONDITIONS[i // 12]
    children = [dict(case_id=str(i + 36), cell=CELLS[i // 3]) for i in range(12)]
    cells = {p["case_id"]: p["cell"] for p in parents + children}
    views = coverage_views(parents, children)
    for key in ("diversity", "two_families", "complementary_families", "four_families"):
        assert len(views[key]) == 36
        assert set(views["second_block"]) <= set(views[key])
        assert [sum(cells[k] == cell for k in views[key]) for cell in CELLS] == [9] * 4
    assert len(views["full_library"]) == 48


def _pack(path, ids, splits):
    with h5py.File(path, "w") as handle:
        handle.attrs.update(target_mode="converged_final", max_modules=12, local_grid_size=64,
                            n_interface_points=64, exclude_module_interior_from_global_points=True)
        handle.create_dataset("case_ids", data=ids, dtype=h5py.string_dtype())
        handle.create_dataset("splits", data=splits, dtype=h5py.string_dtype())
        for key, split in zip(ids, splits, strict=True):
            group = handle.create_group(f"cases/{key}")
            group.attrs.update(split=split, converged=True, packed_unconverged=False)
            group["module_centers"] = MEMBERS[:, :2]
        handle["normalization/mean"] = -1000.


def test_view_excludes_unselected_sources_and_preserves_validation_and_normalization(tmp_path, monkeypatch):
    source, extra = tmp_path / "source.h5", tmp_path / "extra.h5"
    _pack(source, ["0001", "0002", "0273", "0274"], ["train", "train", "test", "test"])
    _pack(extra, ["0701"], ["train"])

    def stats(base, ids):
        assert base == source and ids == ["0002"]
        return native_expansion.SimpleNamespace(stats={"mean": np.array([7.])})

    monkeypatch.setattr(native_expansion, "fit_global_normalizer", stats)
    view = tmp_path / "chosen.h5"
    native_expansion.write_native_view(view, source, ["0002"], ["0274"], {"0701": extra})
    with h5py.File(view) as data:
        assert list(data["case_ids"].asstr()[:]) == ["0002", "0701", "0274"]
        assert list(data["splits"].asstr()[:]) == ["train", "train", "test"]
        assert json.loads(data.attrs["normalization_case_ids"]) == ["0002"]
        assert isinstance(data["cases"].get("0701", getlink=True), h5py.ExternalLink)
        assert data["normalization/mean"][0] == 7.
    with pytest.raises(ValueError, match="validation"):
        native_expansion.write_native_view(view, source, ["0002"], ["0273"])
    with pytest.raises(ValueError, match="membership"):
        native_expansion.write_native_view(view, source, ["0002"], ["0274"], {"0001": extra})
    with pytest.raises(ValueError, match="outside TRAIN"):
        native_expansion.write_native_view(view, source, ["0002"], ["0274"], {"0702": extra})

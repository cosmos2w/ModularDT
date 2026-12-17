from types import SimpleNamespace

import numpy as np
from channelthermal.inverse.redesign_metrics import (
    LayoutLibrary,
    interval_scores,
    layout_distances,
    menu_choice,
    paired_effect,
)


def test_metrics_use_different_neighbors_after_center_matching():
    source = np.array([[2, 1, 0.8], [4, 2, 1.2]])
    candidates = np.array([source[::-1] + [0, 0, 0.2], source + [2, 0, 0], source + [0.1, 0.1, 0.1]])
    library = LayoutLibrary(candidates, [30, 30, 60], ["power_only", "position_only", "joint"])
    row = library.nearest(source, 60)
    assert row["same_count"]["position"] == {"id": "power_only", "value": 0.0, "re": 30.0}
    assert row["same_count"]["power"]["id"] == "position_only"
    assert row["same_count"]["legacy"]["id"] == "joint"
    assert row["same_reynolds"]["eligible"] == 1
    assert library.nearest(source, 50)["same_reynolds"] is None
    rng = np.random.default_rng(123)
    many = rng.uniform(size=(100, 5, 3))
    query = rng.uniform(size=(5, 3))
    exact = layout_distances(query, many)
    row = LayoutLibrary(many, np.arange(100) % 10, range(100)).nearest(query, 2)
    for j, metric in enumerate(("position", "power", "legacy")):
        assert row["same_count"][metric]["id"] == exact[:, j].argmin()
        assert row["same_reynolds"][metric]["id"] == 2 + exact[2::10, j].argmin() * 10


def test_open_boundaries_and_joint_regret():
    term = SimpleNamespace(value=None, lower=0, lower_closed=False, upper=1, upper_closed=True)
    true = [[0, 1], [1, 1], [1, 0.5], [-0.2, 1.3]]
    pred = [[0, 1], [1.3, 0], [-0.1, 0.5], [0.3, 0.3]]
    margin, cost, passed = interval_scores([term, term], true, [1, 2])
    assert margin[0] == cost[0] == 0 and not passed[0]
    result = menu_choice([term, term], true, pred, [1, 2], np.arange(4))
    assert result["useful"] and result["best_set"] == [1, 2]
    assert result["attainable"] and not result["selected_pass"]
    assert result["regret"] == 0.2 and result["top_three"]


def test_clusters_keep_all_seeds_together():
    paired = paired_effect([[1, 0], [0, 1], [1, 1]], [[0, 1], [1, 0], [0, 0]], groups=[1, 1, 1])
    assert paired["higher"] == 1 and paired["equal"] == 2
    assert paired["interval"] == [1 / 3, 1 / 3]

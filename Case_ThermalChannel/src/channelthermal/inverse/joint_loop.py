"""Round 10 feedback and auxiliary ranking of the same observed candidates."""

from time import perf_counter

import numpy as np
import torch

from .inventory_solver import physical_identity
from .joint_response import Potential
from .spatial_conditions import legacy_functional
from .spatial_goals import assess, rank
from .spatial_loop import Episode, NO_HINT, REPEAT, run_episodes
from .spatial_reader import POSITIONS
from .spatial_response_fit import FACTORS, ORIGIN


def joint_episode(snapshot, goal, strategy, std, errors, factor_errors):
    if strategy not in (REPEAT, NO_HINT):
        raise ValueError("Expected a repeated initial request or a refreshed residual request")
    return Episode(snapshot, goal, strategy, std, errors, factor_errors,
                   keep_inventory=True, enable_preference=False)


def run_joint_episodes(episodes, generator, reader, seeds, batch_size=16):
    """Share the stream's random key across rounds, using the global slot for each draw."""
    run_episodes(episodes, generator, reader, seeds, batch_size, round_in_seed=False)


@torch.no_grad()
def rank_same_tree(episode, guidance):
    """Rank identical candidates using auxiliary field changes from the original parent."""
    started = perf_counter()
    goal = episode.goal
    root = episode.initial.snapshot
    field = root.observation.field
    rows = goal.physical.rows
    if goal.ratio_scale is not None:
        rows = (*rows, legacy_functional("transport"), legacy_functional("flow"))
    required = sorted({(term.site, factor) for row in rows for term in row.terms for factor in term.factors})
    if any(factor not in FACTORS or not field.valid[site, factor] for site, factor in required):
        raise ValueError("Original source lacks a required factor for the auxiliary ranking")
    sites = sorted({site for site, _ in required})
    initial_id = physical_identity(field.members, root.source["reynolds"])
    draws = [draw for batch in episode.rounds for draw in batch["draws"] if draw["legal"]
             and draw["physical_id"] != initial_id]
    distinct = {draw["physical_id"]: draw for draw in draws}
    scores = {}
    if distinct:
        potential = Potential(root.source, guidance)
        query = potential.tensor(POSITIONS[sites] - ORIGIN)
        parent = potential.members[None]
        reference = potential(parent, parent.new_ones(parent.shape[:-1], dtype=torch.bool), query)
        size = max(len(draw["members"]) for draw in distinct.values())
        present = np.zeros((len(distinct), size), dtype=bool)
        layouts = np.zeros((len(distinct), size, 3))
        for i, draw in enumerate(distinct.values()):
            members = draw["members"]
            present[i, :len(members)] = True
            layouts[i, :len(members)] = members
        changes = (potential(potential.tensor(layouts), torch.as_tensor(present, device=parent.device), query)
                   - reference).cpu().numpy()
        for (physical_id, draw), change in zip(distinct.items(), changes, strict=True):
            predicted = field.fields.copy()
            predicted[np.ix_(sites, FACTORS)] += change
            scores[physical_id] = assess(goal, field.fields, predicted, field.members, draw["members"],
                                         initial_valid=field.valid, valid=field.valid, errors=episode.errors)
    prefixes = {}
    for prefix in (1, 2, 4, 8):
        eligible = [draw for draw in draws if draw["index"] < prefix and scores[draw["physical_id"]]["available"]]
        selected = min(eligible, key=lambda item: rank(scores[item["physical_id"]], item["index"]), default=None)
        prefixes[prefix] = None if selected is None else selected["index"]
    return dict(prefixes=prefixes, predictions=scores, auxiliary_layout_evaluations=len(distinct) + bool(distinct),
                seconds=perf_counter() - started)

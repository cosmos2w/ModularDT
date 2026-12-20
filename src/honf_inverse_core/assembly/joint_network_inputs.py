"""Stack request rows and sparse organization paths independently of case dimensions."""

import numpy as np
import torch


ROW_KEYS = ("groups", "group_xy", "group_valid", "jacobian", "residual", "supported", "margins")
EDGE_KEYS = ("edge_index", "edge_mass", "edge_terms", "edge_valid")
MEMBER_KEYS = ("members", "member_query_xy", "valid", "present", "free")
SOURCE_KEYS = ("context", "allowed", "environment_nodes", "neutral", "neutral_valid")


def _pad(items, name, length):
    examples = [item[name] for item in items]
    first = examples[0]
    result = np.zeros((len(items), length, *first.shape[1:]), dtype=first.dtype)
    for row, item in zip(result, examples, strict=True):
        row[:len(item)] = item
    return result


def stack_joint_conditions(items, permutations=None, device="cpu", *, rows=None, edges=None):
    """Keep masks and row-specific segments while reindexing moved member slots."""
    items = tuple(items)
    first = items[0]
    batch = len(items)
    n_members = len(first["members"])
    n_receivers = len(first["environment_nodes"])
    environment_keys = ("environment_donors",) if "environment_donors" in first else ()
    n_donors = n_members + len(first.get("environment_donors", first["environment_nodes"]))
    rows = max(len(item["groups"]) for item in items) if rows is None else rows
    edge_sizes = [len(item["edge_index"]) for item in items]
    occupied_edges = sum(edge_sizes)
    edges = occupied_edges if edges is None else edges
    if edges < occupied_edges:
        raise ValueError(f"The {occupied_edges} valid path edges exceed batch capacity {edges}")
    arrays = {key: np.stack([item[key] for item in items]) for key in (*MEMBER_KEYS, *SOURCE_KEYS, *environment_keys)}
    if "source_projector" in first:
        arrays["source_projector"] = np.stack([item["source_projector"] for item in items])
    arrays.update({key: _pad(items, key, rows) for key in ROW_KEYS})
    edge_record = np.repeat(np.arange(batch), edge_sizes)
    for key in EDGE_KEYS:
        values = np.concatenate([item[key] for item in items])
        padding = [(0, edges - occupied_edges)] + [(0, 0)] * (values.ndim - 1)
        arrays[key] = np.pad(values, padding)
    record = np.pad(edge_record, (0, edges - occupied_edges))
    edge_row, side, receiver, owner = arrays["edge_index"].T
    if permutations is not None:
        permutations = np.asarray(permutations)
        position = np.arange(batch)[:, None]
        for key in MEMBER_KEYS:
            arrays[key] = arrays[key][position, permutations]
        arrays["jacobian"] = arrays["jacobian"][np.arange(batch)[:, None, None],
                                                    np.arange(rows)[None, :, None], permutations[:, None]]
        arrays["allowed"] = arrays["allowed"][np.arange(batch)[:, None, None],
                                                  np.arange(4)[None, :, None], permutations[:, None]]
        if "source_projector" in arrays:
            axes = arrays["free"].shape[-1]
            index = (permutations[..., None] * axes + np.arange(axes)).reshape(batch, -1)
            arrays["source_projector"] = arrays["source_projector"][np.arange(batch)[:, None, None],
                                                                       index[:, :, None], index[:, None, :]]
        old_to_new = np.argsort(permutations, axis=1)
        owner[...] = np.where(owner < n_members, old_to_new[record, owner.clip(max=n_members - 1)], owner)
    arrays["edge_index"] = np.column_stack((record, arrays["edge_index"]))
    read = record * rows + edge_row
    destinations = (
        ("receiver", (read * n_receivers + receiver) * 4 + (owner >= n_members) * 2 + side,
         batch * rows * n_receivers * 4),
        ("donor", (read * n_donors + owner) * 2 + side, batch * rows * n_donors * 2),
    )
    for name, indices, length in destinations:
        arrays[f"{name}_order"] = np.argsort(indices, kind="stable")
        arrays[f"{name}_lengths"] = np.bincount(indices, minlength=length)
    return {key: torch.as_tensor(value, device=device) for key, value in arrays.items()}

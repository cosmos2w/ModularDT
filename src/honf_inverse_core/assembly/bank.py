"""Private TRAIN tensors and case-neutral preparation for assembly supervision."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..normalization import MIN_STD
from .types import Normalization, Public, Spec


@dataclass(frozen=True)
class TrainingBank:
    """Aligned scene tensors and each scene's compatible public fitting requests."""

    spec: Spec
    norm: Normalization
    public: Public
    weights: Tensor
    requests: list[list[int]]
    count: Tensor
    control: Tensor
    members: Tensor
    ids: Tensor
    queries: Tensor
    valid: Tensor
    honf: Tensor
    geometry: Tensor
    strength: Tensor
    diagnostics: dict
    case_ids: tuple[str, ...] = ()
    encoded_queries: Tensor | None = None


def align_ids(source, target, *, label: str) -> np.ndarray:
    """Return source indices in target order for an exact one-to-one join."""
    positions = {key: index for index, key in enumerate(source)}
    if len(positions) != len(source) or len(set(target)) != len(target):
        raise ValueError(f"{label} contains duplicate IDs")
    missing = set(target) - positions.keys()
    extra = positions.keys() - set(target)
    if missing or extra:
        raise ValueError(f"{label} has missing IDs {sorted(missing)} and extra IDs {sorted(extra)}")
    return np.asarray([positions[key] for key in target], dtype=np.int64)


def dense_role_reads(
    query_indices: np.ndarray,
    original_ids: np.ndarray,
    coefficients: np.ndarray,
    query_order: np.ndarray,
    inventory: np.ndarray,
    *,
    label: str,
) -> np.ndarray:
    """Accumulate sparse role reads into the aligned query and original-ID axes."""
    if (
        query_indices.ndim != 1
        or query_indices.shape != original_ids.shape
        or original_ids.shape != coefficients.shape
        or query_indices.dtype.kind not in "iu"
        or original_ids.dtype.kind not in "iu"
        or (query_indices < 0).any()
        or (query_indices >= len(query_order)).any()
        or not np.isfinite(coefficients).all()
        or (coefficients < 0).any()
    ):
        raise ValueError(f"{label} has invalid sparse read records")
    target_columns = {key: index for index, key in enumerate(inventory)}
    try:
        columns = np.fromiter((target_columns[key] for key in original_ids), dtype=np.int64, count=len(original_ids))
    except KeyError as error:
        raise ValueError(f"{label} references unknown original ID {error.args[0]}") from None

    target_rows = np.argsort(query_order)[query_indices]
    result = np.zeros((len(query_order), len(inventory)), dtype=np.float64)
    np.add.at(result, (target_rows, columns), coefficients)
    return result


def standardize_targets(
    raw_members: np.ndarray,
    active: np.ndarray,
    member_low: np.ndarray,
    member_high: np.ndarray,
    fields: np.ndarray,
    valid: np.ndarray,
    contexts: np.ndarray,
) -> tuple[Normalization, Tensor, Tensor]:
    """Fit TRAIN-only scales and neutralize unavailable or constant targets."""
    if not np.isfinite(fields[valid]).all() or not np.isfinite(contexts).all():
        raise ValueError("TRAIN has nonfinite available query targets")
    field_values = fields[valid]
    # A channel with no observed population contributes no physical flow loss.
    if len(field_values):
        field_mean = field_values.mean(axis=0, dtype=np.float64)
        field_std = field_values.std(axis=0, dtype=np.float64)
    else:
        field_mean = field_std = np.zeros(fields.shape[-1], dtype=np.float64)
    context_values = contexts.reshape(-1, contexts.shape[-1])
    mean = np.concatenate((field_mean, context_values.mean(axis=0, dtype=np.float64)))
    deviation = np.concatenate((field_std, context_values.std(axis=0, dtype=np.float64)))
    variable = deviation >= MIN_STD
    scale = np.where(variable, deviation, 1.0)

    field_width = len(field_mean)
    queries = np.zeros((*valid.shape, len(mean)), dtype=np.float32)
    queries[..., :field_width][valid] = (field_values - field_mean) / scale[:field_width]
    queries[..., field_width:] = (contexts - mean[field_width:]) / scale[field_width:]
    queries[..., ~variable] = 0

    raw = torch.as_tensor(raw_members, dtype=torch.float32)
    active_tensor = torch.from_numpy(active)
    lower = torch.as_tensor(member_low, dtype=torch.float32)
    upper = torch.as_tensor(member_high, dtype=torch.float32)
    logits = torch.logit((raw[active_tensor] - lower) / (upper - lower), eps=1e-6)
    member_mean = logits.mean(dim=0, dtype=torch.float64).float()
    member_std = logits.double().std(dim=0, unbiased=False).float()
    normalization = Normalization(
        member_low=lower,
        member_high=upper,
        member_mean=member_mean,
        member_std=torch.where(member_std >= MIN_STD, member_std, 1.0),
        query_mean=torch.as_tensor(mean, dtype=torch.float32),
        query_std=torch.as_tensor(scale, dtype=torch.float32),
        query_variable=torch.from_numpy(variable),
    )
    members = torch.zeros_like(raw)
    members[active_tensor] = normalization.encode(raw[active_tensor])
    return normalization, members, torch.from_numpy(queries)


def _entropy(distribution: np.ndarray) -> np.ndarray:
    return -(distribution * np.log(np.where(distribution > 0, distribution, 1.0))).sum(axis=-1)


def geometry_membership(
    positions: np.ndarray,
    centers: np.ndarray,
    active: np.ndarray,
    honf: np.ndarray,
    module_mass: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Match mean conditional read entropy with one distance temperature on TRAIN."""
    distances = np.square(positions[None, :, None, :] - centers[:, None, :, :]).sum(axis=-1)
    distances = np.where(active[:, None, :], distances, np.inf)
    distances -= distances.min(axis=-1, keepdims=True)
    positive = module_mass > 0
    eligible = positive & (active.sum(axis=-1, keepdims=True) >= 2)
    fit_distances = distances[eligible]

    def distribution(squared_distance, temperature):
        mass = np.exp(-squared_distance / temperature)
        return mass / mass.sum(axis=-1, keepdims=True)

    temperature = 1.0
    target_entropy = geometry_entropy = None
    if eligible.any():
        target_entropy = float(_entropy(honf[eligible]).mean())
        # The coordinates are in domain fractions. This range covers hard nearest
        # assignments through effectively uniform assignments, including exact ties.
        log_low, log_high = -36.0, 36.0
        for _ in range(48):
            log_middle = (log_low + log_high) / 2
            trial = distribution(fit_distances, np.exp(log_middle))
            if _entropy(trial).mean() < target_entropy:
                log_low = log_middle
            else:
                log_high = log_middle
        temperature = float(np.exp((log_low + log_high) / 2))
        geometry_entropy = float(_entropy(distribution(fit_distances, temperature)).mean())

    geometry = distribution(distances, temperature)
    geometry[~positive] = 0
    return geometry, {
        "geometry_temperature": temperature,
        "honf_mean_entropy": target_entropy,
        "geometry_mean_entropy": geometry_entropy,
        "entropy_residual": None if geometry_entropy is None else geometry_entropy - target_entropy,
        "eligible_entropy_rows": int(eligible.sum()),
    }

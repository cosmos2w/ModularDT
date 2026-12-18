"""Thermal FIT operations on the union of original public sites and native band cells."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .redesign_metrics import layout_distances
from .response_bank import FIELD_LABEL_MASK, OPERATION_SUPPORTS

CHANNELS = ("u", "v", "p", "omega", "temperature")
PUBLIC = np.arange(7, 64, 16)[:, None] * 128 + np.arange(7, 128, 16)
GRID = np.arange(8192).reshape(64, 128)
BANDS = np.hstack([GRID[:, :10], GRID[:, -10:]])
CELLS = np.r_[PUBLIC.ravel(), np.setdiff1d(BANDS, PUBLIC)]
XY = (np.stack([CELLS % 128, CELLS // 128], axis=-1) + 0.5) * (6 / 64)
_LOOKUP = np.full(8192, -1, dtype=int)
_LOOKUP[CELLS] = np.arange(len(CELLS))
INLET, OUTLET, SECTION = _LOOKUP[GRID[:, :10]], _LOOKUP[GRID[:, -10:]], _LOOKUP[GRID[:, -1]]
NEUTRAL = np.array([1, 3, 5, 9, 11, 17, 19, 27])
TARGET_MASK = np.ones((len(CELLS), 5), bool)
TARGET_MASK[:32] = FIELD_LABEL_MASK
NAMES = (
    "anchor", "temperature_mean", "velocity_mean", "pressure_drop", "flow", "transport", "split",
    "temperature_split", "upper_pair", "lower_pair",
) + tuple(f"{CHANNELS[c]}_q{i:02d}_q{j:02d}" for i, j, c in OPERATION_SUPPORTS)
UNITS = (
    "temperature", "temperature", "velocity", "pressure", "velocity length", "velocity temperature length",
    "velocity temperature length", "temperature", "temperature", "temperature",
) + tuple(("velocity", "velocity", "pressure", "vorticity", "temperature")[c] for _, _, c in OPERATION_SUPPORTS)
DY = 6 / 64
AREA = DY ** 2
LINEAR = np.zeros((len(NAMES), len(CELLS), 5))
PRODUCT = np.zeros((len(NAMES), len(CELLS)))
LINEAR[0, [7, 15, 23, 31], 4] = (-0.5, -0.5, 0.5, 0.5)
LINEAR[1, OUTLET, 4] = LINEAR[2, OUTLET, 0] = 1 / OUTLET.size
LINEAR[3, INLET, 2] = 1 / INLET.size
LINEAR[3, OUTLET, 2] = -1 / OUTLET.size
LINEAR[4, SECTION, 0] = DY
PRODUCT[5, SECTION] = DY
PRODUCT[6, SECTION] = DY * np.repeat([-1, 1], 32)
LINEAR[7, OUTLET[:32], 4] = -2 / OUTLET.size
LINEAR[7, OUTLET[32:], 4] = 2 / OUTLET.size
LINEAR[8, [31, 15], 4] = LINEAR[9, [23, 7], 4] = (1, -1)
for _k, (_i, _j, _c) in enumerate(OPERATION_SUPPORTS, 10):
    LINEAR[_k, [_i, _j], _c] = (1, -1)
REQUIRED = LINEAR != 0
REQUIRED[..., 0] |= PRODUCT != 0
REQUIRED[..., 4] |= PRODUCT != 0
if len(CELLS) != 1304 or np.any(REQUIRED & ~TARGET_MASK):
    raise ValueError("Invalid Thermal observation map or embargoed target")


def reductions(bins=8):
    """Unit area/length means. Each public position retains its own row."""
    if bins not in (4, 8, 16):
        raise ValueError("Use 4, 8 or 16 equal-height strips")
    weights = np.zeros((32 + 3 * bins, len(CELLS)))
    weights[:32, :32] = np.eye(32)
    for index, support in enumerate((INLET, OUTLET, SECTION)):
        rows = support.reshape(bins, -1)
        weights[32 + index * bins + np.arange(bins)[:, None], rows] = 1 / rows.shape[1]
    return weights


def extract(group):
    """Preserve the simulator's converged native fields and material mask."""
    field = group["field"][:].reshape(-1, 5)[CELLS].astype(np.float64)
    fluid = group["module_id"][:].ravel()[CELLS] < 0
    if not fluid[INLET].all() or not fluid[OUTLET].all():
        raise ValueError("A native verification band contains non-fluid cells")
    return field, np.isfinite(field) & fluid[:, None]


def evaluate(fields, valid=None):
    """Evaluate raw physical units. Missing support is never replaced by a measurement."""
    f = np.asarray(fields, dtype=np.float64)
    if f.shape[-2:] != (len(CELLS), 5):
        raise ValueError("Expected the full 1,304-site native support in channel order")
    u, t = f[..., SECTION, 0], f[..., SECTION, 4]
    product = u * t
    points = f[..., :32, 4]
    band = f[..., OUTLET, 4]
    values = [
        (points[..., 23] + points[..., 31] - points[..., 7] - points[..., 15]) / 2,
        band.mean((-2, -1)), f[..., OUTLET, 0].mean((-2, -1)),
        f[..., INLET, 2].mean((-2, -1)) - f[..., OUTLET, 2].mean((-2, -1)),
        DY * u.sum(-1), DY * product.sum(-1),
        DY * (product[..., 32:].sum(-1) - product[..., :32].sum(-1)),
        band[..., 32:, :].mean((-2, -1)) - band[..., :32, :].mean((-2, -1)),
        points[..., 31] - points[..., 15], points[..., 23] - points[..., 7],
        *(f[..., i, c] - f[..., j, c] for i, j, c in OPERATION_SUPPORTS),
    ]
    out = np.stack(values, axis=-1)
    if valid is not None:
        valid = np.asarray(valid, bool)
        for k, mask in enumerate(REQUIRED):
            out[..., k] = np.where(valid[..., mask].all(-1), out[..., k], np.nan)
    return out


def sensitivity(fields):
    """Local derivative with respect to a physical field, before any learned response."""
    f = np.asarray(fields)
    jac = np.broadcast_to(LINEAR, f.shape[:-2] + LINEAR.shape).copy()
    jac[..., 0] += PRODUCT * f[..., None, :, 4]
    jac[..., 4] += PRODUCT * f[..., None, :, 0]
    return jac


def transport_terms(before, after):
    """Return the lower and upper contributions of velocity, temperature and product."""
    f, g = np.asarray(before, float), np.asarray(after, float)
    u, t = f[..., SECTION, 0], f[..., SECTION, 4]
    du, dt = g[..., SECTION, 0] - u, g[..., SECTION, 4] - t
    terms = np.stack((t * du, u * dt, du * dt), -1)
    return DY * terms.reshape(*terms.shape[:-2], 2, 32, 3).sum(-2)


@dataclass(frozen=True)
class Band:
    operation: str
    lower: float | None
    upper: float | None
    lower_closed: bool = True
    upper_closed: bool = True
    guard: bool = False

    def __post_init__(self):
        if self.operation not in NAMES or self.lower is None and self.upper is None:
            raise ValueError("Unknown operation or unbounded demand")
        if self.lo > self.hi or self.lo == self.hi and not (self.lower_closed and self.upper_closed):
            raise ValueError("Empty target band")
        if not all(np.isfinite(x) for x in (self.lower, self.upper) if x is not None):
            raise ValueError("Invalid numerical bound")

    @property
    def index(self):
        return NAMES.index(self.operation)

    @property
    def lo(self):
        return -np.inf if self.lower is None else self.lower

    @property
    def hi(self):
        return np.inf if self.upper is None else self.upper

    def test(self, value):
        return ((value >= self.lo if self.lower_closed else value > self.lo)
                & (value <= self.hi if self.upper_closed else value < self.hi) & np.isfinite(value))

    def margin(self, value):
        return np.minimum(value - self.lo, self.hi - value)


@dataclass(frozen=True)
class Request:
    request_id: str
    base_id: str
    re: float
    start: tuple
    terms: tuple[Band, ...]
    fixed_total: bool = False
    floor: float = 0.0
    member_ids: tuple = ()
    free: tuple = ()

    @classmethod
    def parse(cls, row):
        return cls(
            row["request_id"], row["base_id"], row["re"], tuple(map(tuple, row["start"])),
            tuple(Band(**t) for t in row["terms"]), row.get("fixed_total", False), row.get("floor", 0.0),
            tuple(row.get("member_ids", ())), tuple(map(tuple, row.get("free", ()))),
        )

    def record(self):
        return asdict(self)

    @property
    def required(self):
        return REQUIRED[[t.index for t in self.terms]].any(0)

    @property
    def neutral(self):
        return NEUTRAL[~self.required.any(-1)[NEUTRAL]]

    @property
    def target_power(self):
        return np.sum(np.asarray(self.start, float)[:, 2], dtype=np.float64) if self.fixed_total else None

    def score(self, values, scales, distance=0.0):
        """Physical pass and worst inward margin. Geometry is checked independently."""
        v = np.asarray(values)
        margins = np.stack([t.margin(v[..., t.index]) / scales[t.index] for t in self.terms], -1)
        accepted = np.stack([t.test(v[..., t.index]) for t in self.terms], -1).all(-1)
        margin = np.min(np.where(np.isfinite(margins), margins, -np.inf), -1)
        if self.floor:
            accepted &= np.asarray(distance) > self.floor
        return accepted, margin

    def verify(self, members, values, scales):
        """Recheck the exact serialized design using the public inventory."""
        x, source = np.asarray(members, np.float64), np.asarray(self.start, np.float64)
        if x.shape != source.shape or not np.isfinite(x).all():
            return False
        if self.free and not np.array_equal(x[~np.asarray(self.free, bool)], source[~np.asarray(self.free, bool)]):
            return False
        if (x < (1.45, 1, .5)).any() or (x > (10.55, 5, 2)).any():
            return False
        i, j = np.triu_indices(len(x), 1)
        if np.any(np.hypot(*(x[i, :2] - x[j, :2]).T) < 1.10):
            return False
        if np.any(np.hypot(*(x[:, None, :2] - XY[self.required.any(-1)]).T) < .45001):
            return False
        power = x[:, 2].sum()
        if not len(x) <= power <= 1.5 * len(x) or self.fixed_total and abs(power - self.target_power) > 1e-8:
            return False
        distance = layout_distances(source, x[None])[0, 0] if self.floor else 0.0
        return bool(self.score(values, scales, distance)[0])

"""Public inputs and sparse request assembly for continuous structural edits."""

from dataclasses import dataclass, field
from functools import cached_property
from zlib import crc32

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .field_recipes import (
    LEGACY as CONFIGURATIONS, DERIVATIVE, GEOMETRY, LIMITED, ORGANIZED, REASSIGNED, SAME_SUPPORT_GEOMETRIC_RESPONSE,
    public_treatment,
)
from .spatial_conditions import SpatialCondition, coefficients


ALIGNED_RESPONSE = "Aligned_Receiver_Response"
GEOMETRIC_RESPONSE = "Geometric_Receiver_Response"
REASSIGNED_RESPONSE = "Reassigned_Receiver_Response"
RESPONSE_TREATMENTS = (ALIGNED_RESPONSE, GEOMETRIC_RESPONSE, REASSIGNED_RESPONSE, SAME_SUPPORT_GEOMETRIC_RESPONSE)


def _readonly(value, dtype=None):
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class FieldObservation:
    """Physical values and support, with local coordinates for attached rows."""

    values: np.ndarray
    valid: np.ndarray
    positions: np.ndarray
    measure: np.ndarray
    site_ids: tuple | None = None
    frame: str = ""
    scenario: object = None
    attachment_ids: tuple | None = None
    local_positions: np.ndarray | None = None

    def __post_init__(self):
        values = np.asarray(self.values)
        valid = np.asarray(self.valid, dtype=bool)
        positions = np.asarray(self.positions, dtype=float)
        measure = np.asarray(self.measure, dtype=float)
        if (values.ndim != 2 or min(values.shape) == 0 or valid.shape != values.shape
                or positions.ndim != 2 or len(positions) != len(values) or not positions.shape[1]
                or measure.shape != (len(values),) or not np.isfinite(positions).all()
                or not np.isfinite(measure).all() or (measure < 0).any()
                or not np.isfinite(values[valid]).all()):
            raise ValueError("Expected finite physical observations with matching site and factor masks")
        site_ids = tuple(range(len(values))) if self.site_ids is None else tuple(self.site_ids)
        if len(site_ids) != len(values) or len(set(site_ids)) != len(site_ids):
            raise ValueError("Each physical observation needs a distinct stable site ID")
        if self.attachment_ids is not None or self.local_positions is not None:
            if self.attachment_ids is None or self.local_positions is None:
                raise ValueError("Attached observations need both owner IDs and local coordinates")
            attachment_ids = tuple(self.attachment_ids)
            local = np.asarray(self.local_positions, dtype=float)
            if (len(attachment_ids) != len(values) or local.ndim != 2 or len(local) != len(values)
                    or not local.shape[1] or not np.isfinite(local).all()):
                raise ValueError("Attached coordinates must align with every observation row")
            object.__setattr__(self, "attachment_ids", attachment_ids)
            object.__setattr__(self, "local_positions", _readonly(local))
        object.__setattr__(self, "values", _readonly(np.where(valid, values, 0.)))
        object.__setattr__(self, "valid", _readonly(valid))
        object.__setattr__(self, "positions", _readonly(positions))
        object.__setattr__(self, "measure", _readonly(measure))
        object.__setattr__(self, "site_ids", site_ids)


@dataclass(frozen=True, slots=True)
class FieldPreference:
    """One soft group with weights independent of hard measurement coefficients."""

    sites: tuple
    factor: int
    desired: np.ndarray
    importance: np.ndarray
    scale: float = 1.
    projection: str = "demeaned"
    specified_mean: bool = False
    mandatory: bool = False

    def __post_init__(self):
        sites = tuple(int(site) for site in self.sites)
        desired = np.broadcast_to(np.asarray(self.desired, dtype=float), (len(sites),))
        importance = np.broadcast_to(np.asarray(self.importance, dtype=float), (len(sites),))
        if (not sites or min(sites) < 0 or len(set(sites)) != len(sites) or self.factor < 0
                or not np.isfinite(desired).all() or not np.isfinite(importance).all()
                or (importance < 0).any() or not np.isfinite(self.scale) or self.scale <= 0
                or self.projection not in {"demeaned", "full", "scalar"}):
            raise ValueError("Expected a finite soft field group with unique sites and nonnegative importance")
        order = np.argsort(sites)
        object.__setattr__(self, "sites", tuple(np.asarray(sites)[order]))
        object.__setattr__(self, "desired", _readonly(desired[order]))
        object.__setattr__(self, "importance", _readonly(importance[order]))


@dataclass(frozen=True, slots=True)
class FieldRequest:
    """Remaining hard requirements and separately indexed optional preferences."""

    hard: SpatialCondition
    preferences: tuple[FieldPreference, ...] = ()

    def __post_init__(self):
        seen = set()
        preferences = sorted(self.preferences, key=lambda pref: (pref.factor, pref.sites))
        for pref in preferences:
            atoms = {(site, pref.factor) for site in pref.sites}
            if atoms & seen:
                raise ValueError("Conflicting assignments to the same preferred field atom")
            seen.update(atoms)
        object.__setattr__(self, "preferences", tuple(preferences))
        if any(term.preference is not None for row in self.hard.rows for term in row.terms):
            raise ValueError("Supply soft fields separately from hard measurement terms")


@dataclass(frozen=True, slots=True)
class FieldPaths:
    """Applied site-to-receiver-to-donor paths and optional aligned member contrasts."""

    indices: np.ndarray
    weights: np.ndarray
    contrasts: np.ndarray | None = None
    contrast_valid: np.ndarray | None = None
    environment_donors: np.ndarray | None = None
    projected_values: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class FieldScene:
    """The current observation and physical permissions visible at proposal time."""

    observation: FieldObservation
    members: np.ndarray
    member_positions: np.ndarray
    free: np.ndarray
    scales: np.ndarray
    projector: np.ndarray
    receivers: np.ndarray
    paths: FieldPaths | None = None
    context: np.ndarray = field(default_factory=lambda: np.empty(0))
    member_ids: tuple | None = None
    position_scale: np.ndarray | float = 1.
    position_origin: np.ndarray | float = 0.
    field_scale: np.ndarray | float = 1.
    field_center: np.ndarray | float = 0.
    geometry_length: float | None = None
    receiver_measure: np.ndarray | None = None
    owner_classes: np.ndarray | None = None
    axis_reference: np.ndarray | None = None
    contrast_heads: int | None = None


@dataclass(frozen=True, slots=True)
class FieldDerivatives:
    """Optional source derivatives of normalized hard rows with respect to physical axes."""

    jacobian: np.ndarray
    available: np.ndarray


@dataclass(frozen=True, slots=True)
class FieldPacket:
    source: "PreparedFieldScene"
    rows: np.ndarray
    row_positions: np.ndarray
    atoms: np.ndarray
    atom_rows: np.ndarray
    atom_mass: np.ndarray
    edge_index: np.ndarray
    edge_map: csr_matrix
    derivative: np.ndarray
    derivative_available: np.ndarray
    atom_sites: np.ndarray | None = None
    atom_factors: np.ndarray | None = None
    request: FieldRequest | None = None
    motion_map: object = None


def _rigid_assignment(positions, free, owner_classes, active, key):
    """Reassign the source records within compatible types and axis permissions."""
    labels = np.column_stack((free, active, owner_classes))
    _, classes = np.unique(labels, axis=0, return_inverse=True)
    dest = np.arange(len(positions))
    rng = np.random.default_rng(crc32(str(key).encode()))
    for group in np.unique(classes):
        slots = np.flatnonzero(classes == group)
        if len(slots) < 2:
            continue
        slots = slots[np.lexsort(positions[slots].T[::-1])]
        separation = cdist(positions[slots], positions[slots])
        width = np.median(separation[separation > 0]) if (separation > 0).any() else 1.
        cost = separation / width + rng.uniform(0., .02, separation.shape)
        np.fill_diagonal(cost, len(slots) * (1 + cost.max()))
        old, new = linear_sum_assignment(cost)
        dest[slots[old]] = slots[new]
    return dest


def _geometry_probability(points, references, length):
    distance = cdist(points, references, metric="sqeuclidean")
    score = -0.5 * (distance - distance.min(1, keepdims=True)) / length ** 2
    mass = np.exp(score.clip(min=-50))
    return (mass / mass.sum(1, keepdims=True)).astype("f")


def _source_paths(scene, positions, members, receivers, free, owners, treatment, key):
    paths = scene.paths
    n_members = len(members)
    dimensions = positions.shape[-1]
    n_heads = scene.contrast_heads
    if n_heads is None:
        n_heads = 1 if paths is None or paths.contrasts is None else paths.contrasts.shape[-1]
    if n_heads < 1:
        raise ValueError("Expected a positive receiver contrast feature width")
    contrast = np.zeros((len(receivers), n_members, n_heads), "f")
    valid = np.zeros(contrast.shape[:2], dtype=bool)
    native_donors = None if paths is None else paths.environment_donors
    if native_donors is None:
        environment = receivers
    else:
        if np.ndim(native_donors) != 2 or np.shape(native_donors)[-1] != dimensions:
            raise ValueError("Expected environment donor coordinates in the observation frame")
        environment = (np.asarray(native_donors) - scene.position_origin) / scene.position_scale
    projected = None if paths is None else paths.projected_values
    if projected is not None:
        projected = _readonly(projected, np.float32)
        if (projected.ndim != 3 or projected.shape[:2] != (n_members, n_heads)
                or projected.shape[-1] < 1 or not np.isfinite(projected).all() or paths.contrasts is None):
            raise ValueError("Projected donor values require aligned native contrasts, members and heads")
    if treatment == GEOMETRY:
        return (environment, contrast, valid, None, None if projected is None else np.zeros_like(projected),
                np.arange(n_members))
    if paths is None:
        raise ValueError("Applied paths are unavailable. Select the geometry configuration explicitly")
    native = np.asarray(paths.indices)
    weights = np.asarray(paths.weights, dtype=np.float32)
    donors = n_members + len(environment)
    if (native.shape != (len(weights), 3) or not np.issubdtype(native.dtype, np.integer)
            or (native < 0).any() or (native >= [len(positions), len(receivers), donors]).any()
            or not np.isfinite(weights).all() or (weights < 0).any()):
        raise ValueError("Applied paths must have valid site, receiver and donor indices and nonnegative mass")
    site, receiver, donor = native.astype(np.int64).T
    if paths.contrasts is not None:
        gamma = np.asarray(paths.contrasts, dtype=np.float32)
        if gamma.shape != contrast.shape:
            raise ValueError("Receiver contrast disagrees with the captured member or head order")
        valid = np.isfinite(gamma).all(-1) if paths.contrast_valid is None else np.asarray(paths.contrast_valid, bool)
        if valid.shape != gamma.shape[:2] or not np.isfinite(gamma[valid]).all():
            raise ValueError("Invalid receiver contrast availability")
        contrast = np.where(valid[..., None], gamma, 0.)
    elif paths.contrast_valid is not None:
        raise ValueError("Receiver contrast availability needs aligned values")
    permutation = np.arange(n_members)
    if treatment == REASSIGNED:
        used = np.bincount(donor, weights=weights, minlength=donors)[:n_members] > 0
        permutation = _rigid_assignment(members, free, owners, used, key)
        donor = np.r_[permutation, np.arange(n_members, donors)][donor]
        inverse = np.argsort(permutation)
        contrast, valid = contrast[:, inverse], valid[:, inverse]
        if projected is not None:
            projected = projected[inverse]
    matrix = csr_matrix((weights, (site, receiver * donors + donor)),
                        shape=(len(positions), len(receivers) * donors))
    matrix.eliminate_zeros()
    return environment, contrast, valid, matrix, projected, permutation


class PreparedFieldScene:
    """Observe once. Rebuild the request atoms and path supports for each question."""

    def __init__(self, scene, treatment, key):
        self.observation = observation = scene.observation
        self.treatment = treatment
        self.response_scene = None
        self.geometric_role_mass = None
        if (not np.isfinite(scene.position_scale).all() or (np.asarray(scene.position_scale) <= 0).any()
                or not np.isfinite(scene.position_origin).all()):
            raise ValueError("Expected a finite physical coordinate origin and positive scales")
        self.position = ((observation.positions - scene.position_origin) / scene.position_scale).astype("f")
        self.member_positions = ((np.asarray(scene.member_positions) - scene.position_origin)
                                 / scene.position_scale).astype("f")
        receivers = (np.asarray(scene.receivers) - scene.position_origin) / scene.position_scale
        self.free = _readonly(scene.free, bool)
        self.members = _readonly(scene.members, np.float32)
        if (self.free.ndim != 2 or min(self.free.shape) == 0 or self.members.ndim != 2
                or len(self.members) != len(self.free)
                or self.member_positions.shape != (len(self.free), self.position.shape[1])
                or receivers.ndim != 2 or receivers.shape[1] != self.position.shape[1]
                or not np.isfinite(self.members).all() or not np.isfinite(self.member_positions).all()
                or not np.isfinite(self.position).all() or not np.isfinite(receivers).all()):
            raise ValueError("Incompatible owner descriptors, physical positions or editable axes")
        if not len(receivers):
            if treatment != GEOMETRY:
                raise ValueError("Applied paths need at least one physical receiver")
            receivers = self.member_positions
        self.receivers = np.asarray(receivers, dtype=np.float32)
        owner_classes = (np.zeros((len(self.free), 1)) if scene.owner_classes is None
                         else np.asarray(scene.owner_classes).reshape(len(self.free), -1))
        self.member_ids = tuple(range(len(self.free))) if scene.member_ids is None else tuple(scene.member_ids)
        if len(self.member_ids) != len(self.free) or len(set(self.member_ids)) != len(self.member_ids):
            raise ValueError("Each member needs a distinct stable owner ID")
        self.scales = _readonly(np.broadcast_to(scene.scales, self.free.shape), np.float64)
        self.projector = _readonly(scene.projector, np.float64)
        available = self.free.ravel()
        if (not np.isfinite(self.scales).all() or (self.scales <= 0).any()
                or self.projector.shape != (available.size, available.size)
                or not np.isfinite(self.projector).all()
                or not np.allclose(self.projector, self.projector.T, atol=1e-7)
                or not np.allclose(self.projector @ self.projector, self.projector, atol=1e-7)
                or np.any(abs(self.projector[~available]) > 1e-7)):
            raise ValueError("Expected an orthogonal projector in the permitted standardized tangent space")
        self.rank = int(round(np.trace(self.projector)))
        reference = np.zeros_like(self.scales) if scene.axis_reference is None else np.asarray(scene.axis_reference)
        if reference.shape != self.free.shape or not np.isfinite(reference).all():
            raise ValueError("Expected one normalized reference position or attribute per editable coordinate")
        self.axis_reference = reference.astype("f")
        n_factors = observation.values.shape[-1]
        self.field_scale = np.broadcast_to(np.asarray(scene.field_scale, dtype=float), (n_factors,))
        mean = np.broadcast_to(np.asarray(scene.field_center, dtype=float), (n_factors,))
        if not np.isfinite(self.field_scale).all() or (self.field_scale <= 0).any() or not np.isfinite(mean).all():
            raise ValueError("Expected finite field centers and positive field scales")
        self.standard = np.where(observation.valid, (observation.values - mean) / self.field_scale, 0.).astype("f")
        self.physical = observation.values.astype(np.float64, copy=False)
        self.factor_identity = np.eye(n_factors, dtype=np.float32)
        self.measure = observation.measure
        positive_measure = self.measure[self.measure > 0]
        self.measure_unit = np.median(positive_measure) if len(positive_measure) else 1.
        total = max(self.measure.sum(), np.finfo(float).tiny)
        available_measure = self.measure @ observation.valid
        weights = self.measure[:, None] * observation.valid / np.maximum(available_measure, np.finfo(float).tiny)
        context = np.asarray(scene.context, dtype=float)
        if context.ndim != 1 or not np.isfinite(context).all():
            raise ValueError("Expected a finite vector of prescribed scenario and resource controls")
        self.context = np.r_[context, (weights * self.standard).sum(0), (weights * self.standard ** 2).sum(0),
                             available_measure / total].astype("f")
        path_treatment = {ALIGNED_RESPONSE: ORGANIZED, GEOMETRIC_RESPONSE: ORGANIZED,
                          SAME_SUPPORT_GEOMETRIC_RESPONSE: ORGANIZED,
                          REASSIGNED_RESPONSE: REASSIGNED}.get(treatment, treatment)
        resolved = _source_paths(scene, self.position, self.member_positions, self.receivers,
                                 self.free, owner_classes, path_treatment, key)
        (environment, self.contrast, self.contrast_valid, self.paths,
         self.projected_values, self.donor_assignment) = resolved
        self.environment = np.asarray(environment, dtype=np.float32)
        if not np.isfinite(self.environment).all():
            raise ValueError("Expected finite environment donor coordinates")
        measure = scene.receiver_measure
        if measure is None:
            measure = np.ones(len(receivers))
        measure = np.asarray(measure, dtype=float)
        if measure.shape != (len(receivers),) or not np.isfinite(measure).all() or (measure < 0).any():
            raise ValueError("Expected nonnegative receiver measures in receiver order")
        self.receiving = np.column_stack((self.receivers, np.arcsinh(measure / max(measure.sum(), 1e-20)))).astype("f")
        if treatment == SAME_SUPPORT_GEOMETRIC_RESPONSE:
            self._reweight_native_paths(scene.geometry_length, owner_classes)
        if treatment == GEOMETRIC_RESPONSE:
            _, roles = np.unique(owner_classes, axis=0, return_inverse=True)
            owner_roles = np.eye(int(roles.max()) + 1, dtype=np.float32)[roles]
            self.geometric_role = roles
            environment_mass = np.ones((len(self.environment), 1), dtype=np.float32)
            donor_roles = np.zeros((len(self.members) + len(self.environment), owner_roles.shape[1] + 1), "f")
            donor_roles[:len(self.members), :-1] = owner_roles
            donor_roles[len(self.members):, -1:] = environment_mass
            self.geometric_role_mass = self.paths @ np.tile(donor_roles, (len(receivers), 1))
            self.contrast = np.zeros_like(self.contrast)
            self.contrast_valid = np.zeros_like(self.contrast_valid)
            if self.projected_values is not None:
                self.projected_values = np.zeros_like(self.projected_values)
            self.paths = None
        if treatment in (GEOMETRY, GEOMETRIC_RESPONSE):
            self._prepare_geometry(scene.geometry_length)

    def _prepare_geometry(self, length):
        donor_tree = cKDTree(self.environment) if len(self.environment) else None
        length = self._geometry_length(length)
        count = min(4, len(self.receivers))
        # Sort physical positions to settle equal distances independently of slot order.
        order = np.lexsort(self.receivers.T[::-1])
        distance, index = cKDTree(self.receivers[order]).query(self.position, k=list(range(1, count + 1)))
        probability = np.exp((-0.5 * (distance ** 2 - distance[:, :1] ** 2) / length ** 2).clip(min=-50))
        self.geometric_receivers = order[index], (probability / probability.sum(1, keepdims=True)).astype("f")
        self.geometric_members = _geometry_probability(self.position, self.member_positions, 2 * length)
        self.geometric_environment = None if donor_tree is None else donor_tree.query(self.receivers)[1]
        if self.geometric_role_mass is not None:
            for role in np.unique(self.geometric_role):
                group = self.geometric_role == role
                probability = self.geometric_members[:, group]
                self.geometric_members[:, group] = (probability / probability.sum(1, keepdims=True)
                                                     * self.geometric_role_mass[:, role, None])

    def _geometry_length(self, length):
        if length is None:
            separation = cKDTree(self.receivers).query(self.receivers, k=2)[0][:, 1]
            usable = separation[np.isfinite(separation) & (separation > 0)]
            length = np.median(usable) if len(usable) else 1.
        if not np.isfinite(length) or length <= 0:
            raise ValueError("Expected a positive spatial range for geometry-only paths")
        return length

    def _reweight_native_paths(self, length, owner_classes):
        """Redistribute native site/role mass using distances on the same nonzero tuples."""
        length = self._geometry_length(length)
        donors = np.concatenate((self.member_positions, self.environment)).astype(np.float64)
        _, member_roles = np.unique(owner_classes, axis=0, return_inverse=True)
        environment_role = int(member_roles.max()) + 1
        roles = np.r_[member_roles, np.full(len(self.environment), environment_role)]
        site = np.repeat(np.arange(self.paths.shape[0]), np.diff(self.paths.indptr))
        receiver, donor = np.divmod(self.paths.indices, len(donors))
        group = site * (environment_role + 1) + roles[donor]
        receivers = self.receivers[receiver].astype(np.float64)
        distance = ((self.position[site] - receivers) ** 2 + (receivers - donors[donor]) ** 2).sum(1)
        minimum = np.full(len(self.position) * (environment_role + 1), np.inf)
        np.minimum.at(minimum, group, distance)
        kernel = np.exp(-.5 * (distance - minimum[group]) / length ** 2)
        native_mass = np.bincount(group, weights=self.paths.data)
        kernel_mass = np.bincount(group, weights=kernel)
        replacement = (kernel / kernel_mass[group]) * native_mass[group]
        # The Gaussian is positive on every original tuple. Preserve that support
        # when a very small coefficient cannot be represented in the reader's dtype.
        smallest = np.nextafter(np.float32(0), np.float32(1))
        self.paths.data[:] = np.maximum(replacement, smallest)

    def _geometry_edges(self, sites):
        index, probability = (item[sites] for item in self.geometric_receivers)
        members = self.geometric_members[sites]
        owners = np.broadcast_to(np.arange(len(self.members)), (*index.shape, len(self.members)))
        mass = probability[..., None] * members[:, None]
        if self.geometric_environment is not None:
            owners = np.concatenate((owners, (len(self.members) + self.geometric_environment[index])[..., None]), -1)
            environment = probability
            if self.geometric_role_mass is not None:
                environment = environment * self.geometric_role_mass[sites, -1, None]
            mass = np.concatenate((mass, environment[..., None]), -1)
        count = len(self.members) + len(self.environment)
        return (index[..., None] * count + owners).reshape(len(sites), -1), mass.reshape(len(sites), -1)

    def effect_paths(self, sites):
        """Read applied paths in the supplied site order without request weights."""
        if not len(sites):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty, np.empty(0, dtype=np.float32)
        if self.paths is None:
            address, mass = self._geometry_edges(sites)
            rows = np.repeat(np.arange(len(sites)), address.shape[1])
            address, mass = address.ravel(), mass.ravel()
        else:
            selected = self.paths[sites].tocoo(copy=False)
            rows, address, mass = selected.row, selected.col, selected.data
        if self.geometric_role_mass is not None:
            present = mass > 0.
            rows, address, mass = rows[present], address[present], mass[present]
        receiver, donor = np.divmod(address, len(self.members) + len(self.environment))
        order = np.lexsort((donor, receiver, rows))
        return rows[order], receiver[order], donor[order], mass[order]

    @cached_property
    def effect_incidence(self):
        """Marginalize applied module paths over the fixed parent observation measure."""
        measure = self.measure * self.observation.valid.any(1)
        owners, receivers = len(self.members), len(self.receivers)
        if self.paths is None:
            if self.geometric_role_mass is not None:
                index, probability = self.geometric_receivers
                weighted = self.geometric_members * measure[:, None]
                incidence = np.zeros((receivers, owners))
                np.add.at(incidence, index, probability[..., None] * weighted[:, None])
            else:
                sites, receiver, donor, mass = self.effect_paths(np.arange(len(measure)))
                module = donor < owners
                incidence = np.bincount(receiver[module] * owners + donor[module],
                                        weights=measure[sites[module]] * mass[module],
                                        minlength=receivers * owners).reshape(receivers, owners)
        else:
            incidence = (self.paths.T @ measure).reshape(receivers, -1)[:, :owners]
        total = incidence.sum(1, keepdims=True)
        return _readonly(incidence / np.where(total > 0., total, 1.), np.float32)

    def _pack_paths(self, sites, row, side, mass):
        atom = np.flatnonzero(mass > 0)
        donors, receivers = len(self.members) + len(self.environment), len(self.receivers)
        if not len(atom):
            return np.empty((0, 4), dtype=int), csr_matrix((0, len(sites)), dtype=np.float32)
        if self.paths is None:
            address, weight = self._geometry_edges(sites[atom])
            atom = np.repeat(atom, address.shape[1])
            address, weight = address.ravel(), weight.ravel()
        else:
            selected = self.paths[sites[atom]].tocoo(copy=False)
            atom, address, weight = atom[selected.row], selected.col, selected.data
        if self.geometric_role_mass is not None:
            present = weight > 0.
            atom, address, weight = atom[present], address[present], weight[present]
        key = (2 * row[atom] + side[atom]) * (receivers * donors) + address
        outputs, inverse = np.unique(key, return_inverse=True)
        group, address = np.divmod(outputs, receivers * donors)
        receiver, donor = np.divmod(address, donors)
        edge = np.column_stack((group // 2, group % 2, receiver, donor))
        operator = csr_matrix(((mass[atom] * weight).astype("f"), (inverse, atom)),
                              shape=(len(edge), len(sites)))
        return edge, operator

    def attach_response(self, response):
        """Use identical realized receiver paths in both views of this observation."""
        if self.member_ids != response.member_ids or self.observation is not response.observation:
            raise ValueError("The inverse chart and physical response must describe the same observed state")
        self.response_scene = response
        for attribute in ("paths", "contrast", "contrast_valid", "projected_values", "geometric_role_mass",
                          "donor_assignment"):
            setattr(self, attribute, getattr(response, attribute))
        if response.geometric_role_mass is not None:
            for attribute in ("geometric_receivers", "geometric_members", "geometric_environment"):
                setattr(self, attribute, getattr(response, attribute))
        self.__dict__.pop("effect_incidence", None)

    def _hard(self, row, global_available):
        # Expand products in the shared polynomial basis. Shifted and expanded
        # forms carry the same atoms and normalized weights after unit rescaling.
        weights = coefficients(row)
        atoms = tuple(sorted(weights))
        sites = np.asarray([site for site, _ in atoms], dtype=int)
        first = np.asarray([factors[0] for _, factors in atoms], dtype=int)
        second = np.asarray([factors[-1] for _, factors in atoms], dtype=int)
        product = np.asarray([len(factors) > 1 for _, factors in atoms], dtype=bool)
        valid = self.observation.valid
        physical = self.physical
        live = valid[sites, first] & valid[sites, second]
        values = physical[sites, first] * np.where(product, physical[sites, second], 1.)
        scale = self.field_scale[first] * np.where(product, self.field_scale[second], 1.)
        coefficient = np.asarray([weights[atom] for atom in atoms])
        # Canonicalize the expanded basis too, since a shifted expression and
        # its explicit sum can have different original canonical signs.
        sign = np.sign(coefficient[0]) if len(coefficient) else 1.
        signed = sign * coefficient * scale / row.scale
        coefficient = signed / max(abs(signed).sum(), 1e-30)
        available = global_available and _has_support(valid, row.required_sites, row.required_factors) and live.all()
        level = float(np.dot(signed, values / scale)) if available else 0.
        lo, hi, lo_closed, hi_closed = row.low, row.high, row.low_closed, row.high_closed
        if sign < 0:
            lo, hi, lo_closed, hi_closed = (None if hi is None else -hi), (None if lo is None else -lo), hi_closed, lo_closed
        offset = level if row.mode == "absolute" else 0.
        lo = lo / row.scale - offset if lo is not None else None
        hi = hi / row.scale - offset if hi is not None else None
        low, high = (lo or 0.), (hi or 0.)
        residual = max(low, 0.) + min(high, 0.)
        slack = max(-low, 0.), max(high, 0.)
        demand = row.role == "demand" or "demand" in row.roles
        guard = row.role == "guard" or "guard" in row.roles
        features = _row_features(low, high, lo is not None, hi is not None, lo_closed, hi_closed,
                                 residual, slack, level, available, demand, guard,
                                 supported_mass=float(abs(coefficient[live]).sum()))
        zeros = np.zeros(len(sites))
        return self._atoms(sites, first, second, product, live, coefficient, values / scale, zeros, zeros,
                           abs(signed), zeros, features, signed < 0), sign

    def _preference(self, pref, total):
        sites = np.asarray(pref.sites)
        live = self.observation.valid[sites, pref.factor]
        unsigned = self.measure[sites] * pref.importance
        weights = unsigned / max(total, np.finfo(float).tiny)
        desired = np.asarray(pref.desired) / pref.scale
        if pref.projection == "demeaned" and not pref.specified_mean and unsigned.sum() > 0:
            desired = desired - (unsigned @ desired) / unsigned.sum()
        available = bool((live & (weights > 0)).any())
        if pref.mandatory and not live[weights > 0].all():
            available = False
        features = _row_features(available=available, preference=True,
                                 projection=pref.projection, specified_mean=pref.specified_mean,
                                 supported_mass=float(weights[live].sum()))
        factor = np.full(len(sites), pref.factor)
        zeros = np.zeros(len(sites))
        values = self.observation.values[sites, factor] / self.field_scale[factor]
        return self._atoms(sites, factor, factor, zeros.astype(bool), live, zeros, values, desired,
                           pref.importance, weights, np.ones(len(sites)), features, desired < 0)

    def _atoms(self, sites, first, second, product, valid, coefficient, value, desired,
               importance, weight, prefer, row, side):
        position = self.position[sites]
        centroid = (weight @ position) / weight.sum() if weight.sum() else np.zeros(position.shape[-1])
        scaled_measure = np.arcsinh(self.measure[sites] / self.measure_unit)
        secondary = self.factor_identity[second] * product[:, None]
        live = valid[:, None]
        features = np.column_stack((
            position, position - centroid, position ** 2, position * desired[:, None],
            self.standard[sites], self.observation.valid[sites], self.factor_identity[first], secondary,
            np.where(valid, value, 0.), coefficient, scaled_measure, importance, desired,
            np.maximum(desired, 0.), np.maximum(-desired, 0.), prefer, live, product,
        )).astype("f")
        factors = np.column_stack((first, np.where(product, second, first)))
        return row, centroid, sites, features, weight.astype("f") * valid, side, factors

    def pack(self, request, derivative=None):
        """Join only the current observation with the complete supplied request."""
        hard = request.hard
        shape = self.observation.values.shape
        if (max(hard.required_sites, default=-1) >= shape[0]
                or any(site >= shape[0] or factor >= shape[1] for site, factor in hard.required_factors)
                or any(max(pref.sites) >= shape[0] or pref.factor >= shape[1] for pref in request.preferences)):
            raise ValueError("Request references an unknown physical site or factor")
        available = _has_support(self.observation.valid, hard.required_sites, hard.required_factors)
        sides = [self._hard(row, available and not hard.impossible) for row in hard.rows]
        rows, signs = map(list, zip(*sides, strict=True))
        totals = np.zeros(shape[1])
        for pref in request.preferences:
            totals[pref.factor] += self.measure[list(pref.sites)] @ pref.importance
        rows.extend(self._preference(pref, totals[pref.factor]) for pref in request.preferences)
        features, centers, sites, atoms, mass, side, factors = zip(*rows, strict=True)
        atoms = np.concatenate(atoms)
        atom_rows = np.repeat(np.arange(len(rows)), [len(part) for part in sites])
        mass = np.concatenate(mass)
        atom_sites = np.concatenate(sites)
        edges, edge_map = self._pack_paths(atom_sites, atom_rows, np.concatenate(side), mass)
        jacobian = np.zeros((len(rows), *self.free.shape), "f")
        present = np.zeros(len(rows), bool)
        if self.treatment == DERIVATIVE:
            if derivative is None:
                raise ValueError("The derivative-assisted configuration requires explicit source derivatives")
            raw = np.asarray(derivative.jacobian)
            present_hard = np.asarray(derivative.available, dtype=bool)
            if (raw.shape != jacobian[:len(hard.rows)].shape or present_hard.shape != (len(hard.rows),)
                    or not np.isfinite(raw[present_hard]).all()):
                raise ValueError("Derivative features disagree with current hard rows and editable axes")
            physical = np.where(present_hard[:, None, None], raw, 0.)
            scaled = physical * np.asarray(signs)[:, None, None] * self.scales
            present[:len(hard.rows)] = present_hard
            jacobian[:len(hard.rows)] = (scaled.reshape(len(hard.rows), -1) @ self.projector).reshape(raw.shape)
        elif derivative is not None:
            raise ValueError("Source derivatives are exclusive to the derivative-assisted configuration")
        return FieldPacket(self, np.asarray(features, dtype="f"), np.asarray(centers, dtype="f"), atoms,
                           atom_rows, mass, edges, edge_map, jacobian, present, atom_sites, np.concatenate(factors),
                           request)


def _has_support(valid, sites, factors):
    if sites and not valid[list(sites)].any(-1).all():
        return False
    if factors:
        sites, channels = np.asarray(factors).T
        return bool(valid[sites, channels].all())
    return True


def _row_features(low=0., high=0., has_low=False, has_high=False, low_closed=False, high_closed=False,
                  residual=0., slack=(0., 0.), level=0., available=False, demand=False, guard=False,
                  preference=False, projection=None, specified_mean=False, supported_mass=0.):
    return np.r_[low, high, residual, slack, level, has_low, has_high, low_closed, high_closed,
                 available, demand, guard, preference, projection == "demeaned", projection == "full",
                 projection == "scalar", specified_mean, supported_mass].astype("f")


def prepare_field_scene(scene, treatment=ORGANIZED, *, key=""):
    resolved = treatment if treatment == SAME_SUPPORT_GEOMETRIC_RESPONSE else public_treatment(treatment)
    return PreparedFieldScene(scene, resolved, key)


def prepare_response_scene(scene, treatment=ALIGNED_RESPONSE, *, key=""):
    """Build a physical view with the binding's physically present axes and types."""
    if treatment not in RESPONSE_TREATMENTS:
        raise ValueError(f"Unknown physical response treatment {treatment!r}")
    return PreparedFieldScene(scene, treatment, key)

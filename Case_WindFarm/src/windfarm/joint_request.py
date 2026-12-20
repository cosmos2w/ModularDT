"""Wind velocity request on observed 3-D sites with planar turbine permissions."""

import numpy as np

from honf_inverse_core.assembly.joint_coordinates import tangent


def velocity_request(members, features, environment, xyz, velocity, scale, mass, indices, coefficients,
                     *, component, interval, capacity=None):
    """Pack a fixed-inventory wind intervention. No local response estimator is assumed."""
    n = len(members)
    slots = (capacity if capacity is not None else n) + 1
    if slots <= n or members.shape != (n, 3):
        raise ValueError("Expected physical turbine centres and room for the reserved slot")
    low, high = interval
    valid = np.isfinite(velocity)
    if (not valid[:, component].all() or high < low or np.any(scale <= 0)
            or np.any(mass < 0) or not mass.sum() > 0):
        raise ValueError("Expected an observed velocity component and valid bounds and weights")
    normalized = np.where(valid, velocity / scale, 0.)
    weight = mass / mass.sum()
    factors = np.eye(velocity.shape[1])[component]
    terms = np.column_stack([xyz, normalized, valid, np.broadcast_to(factors, velocity.shape)])
    query, receiver, donor = np.asarray(indices, np.int64).T
    donors = np.where(donor < n, donor, donor + slots - n)
    edge_index = np.column_stack([np.zeros((len(query), 2), np.int64), receiver, donors])
    present = np.arange(slots) < n
    active = np.broadcast_to(present[:, None], (slots, 2)).copy()
    allowed = np.zeros((4, slots), bool)
    allowed[0, -1] = True
    points = np.pad(members, ((0, slots - n), (0, 0)))
    member_features = np.column_stack([points, np.pad(features, ((0, slots - n), (0, 0)))])
    return dict(members=member_features.astype("f"), member_query_xy=points.astype("f"), valid=present,
                present=present, free=active, allowed=allowed, context=np.array([n], "f"),
                environment_nodes=environment.astype("f"), neutral=terms.astype("f"), neutral_valid=valid.any(1),
                groups=np.array([[*factors, low, high, *(weight @ normalized)]], "f"),
                group_xy=(weight @ xyz)[None].astype("f"), group_valid=np.ones(1, bool),
                edge_index=edge_index, edge_mass=(coefficients * weight[query]).astype("f"),
                edge_terms=terms[query].astype("f"), edge_valid=np.ones(len(query), bool),
                jacobian=np.zeros((1, slots, 2), "f"), supported=np.zeros(1, bool),
                margins=np.array([[low, high]], "f"), residual=np.array([np.clip(0., low, high)], "f"),
                source_projector=tangent(active, np.ones(2)).astype("f"))

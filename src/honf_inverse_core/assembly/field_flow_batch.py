"""Stack ragged requests without duplicating per-site features for path edges."""

import numpy as np
import torch


PHYSICAL_RESPONSE = 'physical'


def stack_field_conditions(packets, device="cpu", *, owners=None, response=False, receiver_value_dim=None):
    """Pad scene records and keep a sparse map from source atoms to paths."""
    packets = tuple(packets)
    if not packets:
        raise ValueError("Expected at least one field request to collate")
    sources = tuple(packet.source for packet in packets)
    first, batch = sources[0], len(sources)
    axes = first.free.shape[1]
    row_count = max(len(packet.rows) for packet in packets)
    required_owners = max(len(source.members) for source in sources)
    owners = required_owners if owners is None else owners
    if owners < required_owners:
        raise ValueError("The collated owner capacity is smaller than a scene")
    receivers = max(len(source.receivers) for source in sources)
    environment = max(len(source.environment) for source in sources)
    donors = owners + environment

    def source_arrays(name, capacity):
        sample = getattr(first, name)
        result = np.zeros((batch, capacity, *sample.shape[1:]), dtype=sample.dtype)
        for i, source in enumerate(sources):
            values = getattr(source, name)
            result[i, :len(values)] = values
        return result

    arrays = {name: source_arrays(name, owners)
              for name in ("members", "member_positions", "free", "axis_reference")}
    effect_request = None
    if response:
        from .field_effect_batch import stack_effect_request

        if response == PHYSICAL_RESPONSE:
            if any(packet.motion_map is None or packet.request is None for packet in packets):
                raise ValueError('Finite response requires physical requests and a realizable motion chart')
            effect_request = stack_effect_request(packets, device, owners, row_count, receiver_value_dim, physical=True)
        else:
            effect_request = stack_effect_request(packets, device, owners, row_count, receiver_value_dim)
    elif any(source.projected_values is not None for source in sources):
        if any(source.projected_values is None for source in sources):
            raise ValueError("Each scene in a signed receiver batch requires an explicit value chart")
        arrays["projected_values"] = source_arrays("projected_values", owners)
    arrays.update(
        receiving=source_arrays("receiving", receivers),
        environment=source_arrays("environment", environment),
        context=np.stack([source.context for source in sources]),
        rank=np.asarray([source.rank for source in sources]),
        member_valid=np.arange(owners)[None] < np.asarray([len(source.members) for source in sources])[:, None],
        rows=np.zeros((batch, row_count, packets[0].rows.shape[-1]), "f"),
        row_positions=np.zeros((batch, row_count, first.member_positions.shape[-1]), "f"),
        row_valid=np.arange(row_count)[None] < np.asarray([len(packet.rows) for packet in packets])[:, None],
        projector=np.zeros((batch, owners * axes, owners * axes), "f"),
        derivative=np.zeros((batch, row_count, owners, axes), "f"),
        derivative_available=np.zeros((batch, row_count), bool),
    )
    edge_index, edge_gamma, edge_live, edge_mass, lengths, cols, coefficients = [], [], [], [], [], [], []
    atoms, atom_mass, atom_rows, atom_lengths = [], [], [], []
    atom_offset = 0
    for i, packet in enumerate(packets):
        source = packet.source
        members, size = len(source.members), len(packet.rows)
        arrays["rows"][i, :size] = packet.rows
        arrays["row_positions"][i, :size] = packet.row_positions
        arrays["projector"][i, :members * axes, :members * axes] = source.projector
        arrays["derivative"][i, :size, :members] = packet.derivative
        arrays["derivative_available"][i, :size] = packet.derivative_available
        row, side, receiver, donor = packet.edge_index.T
        module = donor < members
        gamma = np.zeros((len(row), source.contrast.shape[-1]), "f")
        available = np.zeros(len(row), bool)
        gamma[module] = source.contrast[receiver[module], donor[module]]
        available[module] = source.contrast_valid[receiver[module], donor[module]]
        edge_index.append(np.column_stack((np.full(len(row), i), row, side, receiver,
                                           donor + (owners - members) * ~module)))
        edge_gamma.append(gamma)
        edge_live.append(available)
        matrix = packet.edge_map
        edge_mass.append(np.asarray(matrix.sum(axis=1)).ravel())
        lengths.append(np.diff(matrix.indptr))
        cols.append(matrix.indices.astype(np.int64) + atom_offset)
        coefficients.append(matrix.data)
        atoms.append(packet.atoms)
        atom_mass.append(packet.atom_mass)
        atom_rows.append(packet.atom_rows + i * row_count)
        atom_lengths.append(np.bincount(packet.atom_rows, minlength=row_count))
        atom_offset += len(packet.atoms)

    edge = np.concatenate(edge_index)
    record, row, side, receiver, donor = edge.T
    read = record * row_count + row
    role = donor >= owners
    receiver_key = ((read * receivers + receiver) * 2 + role) * 2 + side
    donor_key = (read * donors + donor) * 2 + side
    for name, index, size in (("receiver", receiver_key, batch * row_count * receivers * 4),
                              ("donor", donor_key, batch * row_count * donors * 2)):
        arrays[f"{name}_order"] = np.argsort(index, kind="stable")
        arrays[f"{name}_lengths"] = np.bincount(index, minlength=size)
    module = ~role
    if "projected_values" in arrays or (effect_request is not None and effect_request[0].projected.shape[-1]):
        # Preserve the two coefficient sides under each receiver and donor.
        for label, keys, size in (("receiver", (read * receivers + receiver) * 2 + side,
                                   batch * row_count * receivers * 2),
                                  ("member", (read * owners + donor) * 2 + side,
                                   batch * row_count * owners * 2)):
            indices = keys[module]
            arrays["signed_" + label + "_order"] = np.argsort(indices, kind="stable")
            arrays["signed_" + label + "_lengths"] = np.bincount(indices, minlength=size)
    incident_key = ((read[module] * receivers + receiver[module]) * owners + donor[module]) * 2 + side[module]
    arrays.update(edge_index=edge, edge_gamma=np.concatenate(edge_gamma), edge_live=np.concatenate(edge_live),
                  edge_mass=np.concatenate(edge_mass), module_edges=np.flatnonzero(module),
                  incident_key=incident_key, atoms=np.concatenate(atoms), atom_mass=np.concatenate(atom_mass),
                  atom_rows=np.concatenate(atom_rows), atom_lengths=np.concatenate(atom_lengths),
                  route_atoms=np.concatenate(cols), route_lengths=np.concatenate(lengths),
                  route_coefficients=np.concatenate(coefficients))
    result = {name: torch.as_tensor(value, device=device) for name, value in arrays.items()}
    if effect_request is not None:
        result["effect_request"] = effect_request
        effects = effect_request[0]
        if effects.projected.shape[-1]:
            result["projected_values"] = effects.projected
            result["projected_values_available"] = effects.projected_valid
    if response == PHYSICAL_RESPONSE:
        result['finite_packets'] = packets
    return result

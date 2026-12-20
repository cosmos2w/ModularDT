"""One captured Thermal state, one field packet, independent complete edits."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from honf_runtime.compat import load_trusted_checkpoint
from honf_inverse_core.assembly.inventory_decisions import decisions
from honf_inverse_core.assembly.inventory_fit import CHECKPOINT_SCHEMA
from honf_inverse_core.assembly.inventory_network import CONFIGURATIONS, Context, InventoryFlow
from honf_inverse_core.assembly.inventory_paths import integrate

from .inventory_encoding import (
    CENTER, MAX_ROWS, RANGE, SLOTS, FieldPacket, SourceSnapshot, field_features, free_coordinates,
    occupancy_patterns, receiver_features, row_features, source_arrays,
)
from .inventory_geometry import realize, static_failures
from .inventory_packets import OPERATIONS
from .inventory_routes import prepare_routes
from .inventory_solver import physical_identity


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _as_array(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _plain(item):
    if isinstance(item, dict):
        return {k: _plain(v) for k, v in item.items()}
    if isinstance(item, (np.ndarray, np.generic)):
        return item.tolist()
    if isinstance(item, (tuple, list)):
        return [_plain(v) for v in item]
    return item


def read_source(reader, source):
    """Capture the actual source once. The caller owns the attempt ledger."""
    result = reader.read([source["capture_id"]], [np.asarray(source["members"], float)],
                         [source["reynolds"]], [source["member_ids"]])
    return SourceSnapshot(source, result[0])


def conditioning(snapshot, packet, normalization, treatment):
    source, observation = snapshot.source, snapshot.observation
    frozen = observation.field
    arrays = source_arrays(source)
    groups = []
    for row in packet.rows:
        fields = field_features(frozen.fields, frozen.valid, OPERATIONS[row["op"]], normalization)
        groups.append(np.concatenate((fields, row_features(row))))
    locks = np.column_stack((source["locked_survival"], source["locked_axes"]))
    prepared = prepare_routes(observation, np.stack([OPERATIONS[r["op"]].signed_weights() for r in packet.rows]),
                              treatment=treatment, locks=locks, key=source["capture_id"])
    g = len(groups)
    features = receiver_features(prepared.environment_mass, prepared.environment_features)
    arrays.update(
        group_valid=np.arange(MAX_ROWS) < g,
        groups=np.pad(np.stack(groups), ((0, MAX_ROWS - g), (0, 0))),
        routes=np.pad(prepared.member, ((0, MAX_ROWS - g), (0, 0), (0, 0), (0, SLOTS - len(source["members"])))),
        environment=np.pad(features, ((0, MAX_ROWS - g), (0, 0), (0, 0), (0, 0))),
    )
    return arrays, prepared.intervention


def _decode(source, packet, final, active, proposal, index):
    from .multiregion_operations import XY
    required = packet.required_xy
    if source.get("required_public"):
        required = np.concatenate((required, XY[[int(key.removeprefix("q")) for key in source["required_public"]]]))
    if source["power_mode"] == "socket":
        order, _, _ = occupancy_patterns(source)
        count = int(final.sum())
        occupied = np.array(order)[final[:len(order)]].tolist()
        total = float(source["power_bounds"][0])
        cells = np.array(source["socket_sites"])[occupied]
        x = np.column_stack((cells, np.full(count, total / count)))
        failures = static_failures(x, allowed_counts=source["allowed_counts"],
                                   fixed_total=total, required_xy=required)
        previous = dict(zip(source["source_occupancy"], source["member_ids"], strict=True))
        ids = [previous.get(slot, f"new_socket_{slot}") for slot in occupied]
        return dict(legal=not failures, raw_legal=not failures, raw_members=x, members=None if failures else x,
                    member_ids=ids, occupancy=occupied, raw_failures=failures, reason=failures[0] if failures else None,
                    correction=0., iterations=0, repair_steps=0)
    n = len(source["members"])
    slots = np.r_[np.arange(n), SLOTS - 1] if final[-1] else np.arange(n)
    fixed = source["power_mode"] == "fixed"
    total = source["power_bounds"][0] if fixed else None
    return realize(source["members"], source["member_ids"], final[:n], active[slots], proposal[slots],
                   fixed_total=total, power_bounds=source["power_bounds"], required_xy=required,
                   locked=source["locked_axes"],
                   must_keep=source["locked_survival"], allowed_counts=source["allowed_counts"],
                   birth_id=f"new_disk_{index}" if final[-1] else None)


def mechanism(source, answer):
    if not answer["legal"]:
        return "rejected"
    x, y = np.array(source["members"]), np.array(answer["members"])
    if len(x) != len(y):
        return "net_increase" if len(x) < len(y) else "net_decrease"
    ids = list(answer["member_ids"])
    if set(ids) != set(source["member_ids"]):
        return "replacement"
    difference = abs(y[[ids.index(k) for k in source["member_ids"]]] - x)
    position = (difference[:, :2] > 1e-8).any()
    power = (difference[:, 2] > 1e-8).any()
    return ("hold", "power_only", "motion_only", "motion_and_power")[int(position) * 2 + int(power)]


def _random_inputs(seed, count, device, zero_last):
    streams = np.random.SeedSequence(seed).spawn(2)
    categorical, normal = (np.random.default_rng(child) for child in streams)
    uniforms = {name: torch.tensor(categorical.random(count), device=device)
                for name in ("hold", "inventory", "survivors", "occupancy", "power_activity")}
    uniforms["position_activity"] = torch.tensor(categorical.random((count, SLOTS + 1)), device=device)
    noise = normal.standard_normal((count, SLOTS, 3), dtype=np.float32)
    if zero_last:
        noise[-1] = 0.
    return uniforms, torch.as_tensor(noise, device=device)


class InventoryGenerator:
    condition = staticmethod(conditioning)

    def __init__(self, model, normalization, configuration, seed, epoch, *, treatment=None):
        self.model, self.normalization = model.eval(), normalization
        self.configuration, self.seed, self.epoch = configuration, seed, epoch
        self.device = next(model.parameters()).device
        self.treatment = treatment or CONFIGURATIONS[configuration][0] + "_Field_Flow"

    @classmethod
    def load(cls, checkpoint, device="cpu"):
        state = load_trusted_checkpoint(Path(checkpoint))
        if state["schema"] != CHECKPOINT_SCHEMA:
            raise ValueError("Expected an inventory flow checkpoint")
        model = InventoryFlow(**state["dimensions"])
        model.load_state_dict(state["model"])
        return cls(model.to(device), state["normalization"], state["configuration"], state["seed"], state["epoch"])

    @torch.inference_mode()
    def draw(self, snapshot, packet: FieldPacket, *, seed, count=8, treatment=None, keep_inventory=False,
             supplied=None, zero_last=False, trace=False, method="euler", evaluations=8, slot_offset=0, proposal_transform=None):
        """One autonomous call. Optional supplied masks and route interventions are diagnostics."""
        if zero_last and supplied is None:
            raise ValueError("The deterministic control requires a supplied record")
        if count < 1:
            raise ValueError("Expected a positive number of samples")
        start = perf_counter()
        source, device = snapshot.source, self.device
        inputs, intervention = self.condition(snapshot, packet, self.normalization, treatment or self.treatment)
        batch = {k: torch.as_tensor(np.asarray(v), device=device).unsqueeze(0) for k, v in inputs.items()}
        _synchronize(device)
        conditioned = perf_counter()
        encoded = self.model.encode(batch)
        context = Context(*(x.expand(count, *x.shape[1:]) for x in encoded))
        batch = {k: v.expand(count, *v.shape[1:]) for k, v in batch.items()}
        uniforms, noise = _random_inputs(seed, count, device, zero_last)
        if supplied is None:
            choice, terms, probabilities = decisions(self.model, context, batch, uniforms=uniforms,
                                                     keep_inventory=keep_inventory)
            probs = {k: _as_array(v) for k, v in probabilities.items() if k != "power_activity"}
            factors = {k: _as_array((-nll).exp()) for k, (nll, _) in terms.items()}
            logp = _as_array(-sum(nll for nll, _ in terms.values()))
            if not np.isfinite(logp).all():
                raise ValueError("An impossible decision was sampled")
            final, active = (_as_array(choice[k]) for k in ("final", "active"))
        else:
            final, active = (np.repeat(np.asarray(supplied[k], bool)[None], count, 0) for k in ("final", "active"))
            probs, factors = {}, {}
            logp = [None] * count
        selected = perf_counter()
        scales = np.asarray(self.normalization["coordinate_scales"])
        ref, p, _ = (np.stack(item) for item in zip(*(
            free_coordinates(source, f, a, scales) for f, a in zip(final, active, strict=True)), strict=True))
        rank = np.rint(np.trace(p, axis1=-2, axis2=-1).sum(1)).astype(int)
        z = np.zeros_like(ref)
        live = np.flatnonzero(rank)
        paths = {}
        if len(live):
            index = torch.as_tensor(live, device=device)
            args = (Context(*(v[index] for v in context)), torch.as_tensor(final[live], device=device),
                    torch.as_tensor(active[live], device=device),
                    torch.as_tensor((ref[live] - CENTER) / RANGE, dtype=torch.float32, device=device))
            encoded, history = integrate(lambda state, time: self.model.velocity(*args, state, time),
                                         noise[index], torch.as_tensor(p[live], device=device, dtype=torch.float32),
                                         method=method, evaluations=evaluations, trace=trace)
            z[live] = _as_array(encoded)
            if history:
                paths = dict(zip(live, _as_array(torch.stack(history, 1)), strict=True))
        # A final FP64 projection removes integration roundoff before testing raw feasibility.
        z = np.einsum("bcij,bjc->bic", p, z)
        proposed = ref + z * scales
        prior_active = active
        if proposal_transform is not None:
            if supplied is not None:
                raise ValueError("Proposal transforms require an autonomous draw")
            proposed, active, extra = proposal_transform(
                snapshot, packet, final, active, proposed, uniforms["position_activity"][:, 1:], trace)
        integrated = perf_counter()
        draws = []
        for i in range(count):
            result = _decode(source, packet, final[i], active[i], proposed[i], i + slot_offset)
            n = len(source["members"])
            selected_ids = [k for k, ok in zip(source["member_ids"], final[i, :n], strict=True) if ok]
            deleted_ids = [k for k in source["member_ids"] if k not in selected_ids]
            new_ids = [k for k in result["member_ids"] if k not in source["member_ids"]]
            details = {k: v[i] for k, v in probs.items() if k != "power_activity"}
            result.update(
                index=i + slot_offset, seed=seed, kind=mechanism(source, result), survivors=selected_ids, deleted=deleted_ids,
                births=new_ids, final=final[i], active=active[i], rank=rank[i], log_probability=logp[i],
                probabilities=details, selected_probabilities={k: float(v[i]) for k, v in factors.items()},
                nfe=evaluations if rank[i] else 0, method=method,
                diagnostic_record=supplied is not None, zero_noise=zero_last and i == count - 1,
                physical_id=physical_identity(result["members"], source["reynolds"]) if result["legal"] else None,
            )
            if trace:
                result.update(encoded_path=paths.get(i, []), affine_reference=ref[i], normalized_proposal=z[i])
            if proposal_transform is not None:
                # The original probabilities and path describe only the sampled prior.
                prior = {key: result.pop(key) for key in (
                    "rank", "log_probability", "probabilities", "selected_probabilities",
                    "encoded_path", "affine_reference", "normalized_proposal") if key in result}
                result.update(prior=dict(prior, active=prior_active[i]), **extra[i])
            draws.append(_plain(result))
        finished = perf_counter()
        return _plain(dict(source_id=source["source_id"], family_id=source["family_id"], rows=packet.rows,
                           configuration=self.configuration, model_seed=self.seed, epoch=self.epoch,
                           treatment=treatment or self.treatment, keep_inventory=keep_inventory,
                           intervention=intervention, draws=draws, timing_seconds=dict(
                               route=conditioned - start, discrete=selected - conditioned, integration=integrated - selected,
                               decode=finished - integrated, total=finished - start)))

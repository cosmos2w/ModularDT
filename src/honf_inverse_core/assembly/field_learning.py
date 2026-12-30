"""Matched owner visits and objectives for the calibrated field editor."""

from pathlib import Path
import json

import numpy as np
import torch
from torch.nn import functional as F

from .competitive_motion import competitive_imitation, competitive_targets, field_gain, motion_error
from .relocation_context import group_index

TERMS = (("group", 1.), ("motion", 1.5), ("response", .7))
REQUEST_KEYS = ("signed", "guard", "benefit", "nominal")


def visit_schedule(owners, epochs, collected):
    """Each owner occurs once per epoch, alternating coverage with four visited states."""
    epoch = np.arange(epochs)[:, None]
    index = np.arange(owners)[None, :]
    phase = epoch + index
    states = np.broadcast_to(index, phase.shape).copy()
    if collected:
        if owners % 2:
            raise ValueError("Balanced coverage and collected visits require an even number of owners")
        states = np.where(phase % 2, owners + 4 * index + (phase // 2) % 4, states)
    library = np.random.default_rng(608).integers(64, size=states.shape)
    return states, library


class FieldMenus:
    """Precompute only the fields of the selected routing control for each visit."""

    def __init__(self, coverage, *, collection=None, route="applied", zero_prior=False, teaching=False, device):
        bank = torch.load(coverage, map_location="cpu", weights_only=True)
        self.normalization = bank["normalization"]
        owners = bank["owners"]
        if len(set(owners)) != len(owners):
            raise ValueError("Duplicate FIT owner")
        self.teaching = teaching
        groups = group_index(bank["members"])
        self.groups = torch.as_tensor(groups, device=device)
        self.provider = dict(coverage=str(Path(coverage).resolve()), route=route, zero_prior=zero_prior,
                             teaching=teaching, owners=owners, checkpoint=bank["checkpoint"],
                             diagnostics=bank["diagnostics"], monitor=bank["monitor"], request_seed=608,
                             visits="One visit per owner. Alternate coverage and rotating collection depths.")
        rows = list(bank["rows"])
        for index, uid in enumerate(owners):
            if rows[index] != [uid, "fit", -1]:
                raise ValueError("Coverage owner or ordering mismatch")
        monitoring, diagnostic = [], []
        for i, (uid, split, depth) in enumerate(rows):
            if split == "development" and uid in bank["monitor"]:
                monitoring.append(i)
            elif split == "fit" and uid in bank["diagnostics"]:
                diagnostic.append(i)
        if len(monitoring) != 2 * len(bank["monitor"]) or len(diagnostic) != 2 * len(bank["diagnostics"]):
            raise ValueError("Each diagnostic owner needs both root and later state")
        self.selection = dict(monitoring=torch.tensor(monitoring, device=device),
                              training_diagnostic=torch.tensor(diagnostic, device=device))
        train = list(range(len(owners)))
        chunks = [bank["pack"]]
        if collection:
            extra = torch.load(collection, map_location="cpu", weights_only=True)
            expected = [[uid, "fit", depth] for uid in owners for depth in range(4)]
            if (extra["rows"] != expected or extra["checkpoint"] != bank["checkpoint"]
                    or extra["coverage"] != self.provider["coverage"] or extra["members"] != bank["members"]):
                raise ValueError("Collection differs from the requested owners, states or field provider")
            train.extend(range(len(rows), len(rows) + len(expected)))
            rows.extend(expected)
            self.provider.update(collection=str(Path(collection).resolve()), allocation=extra["allocation"])
            chunks.append(extra["pack"])
        schedule, requests = visit_schedule(len(owners), 1000, bool(collection))
        self.states = torch.as_tensor(np.asarray(train)[schedule], device=device)
        self.requests = torch.as_tensor(requests, device=device)
        self.provider["rows"] = rows
        self.inputs = {}
        for key in chunks[0]:
            name = key
            if key.startswith(("slope_", "edges_", "overlap_")):
                if not key.endswith("_" + route):
                    continue
                name = key.split("_")[0]
            value = torch.cat([chunk[key] for chunk in chunks]).to(device)
            self.inputs[name] = torch.zeros_like(value) if name == "slope" and zero_prior else value

    def size(self, split):
        return self.states.size(1) if split == "training" else len(self.selection[split])

    def batch(self, split, indices, *, epoch, device):
        ids = indices.to(device)
        if split == "training":
            selected = self.states[epoch - 1, ids]
            request = self.requests[epoch - 1, ids]
        else:
            selected, request = self.selection[split][ids], torch.zeros_like(ids)
        inputs = {key: value[selected, request] if key in REQUEST_KEYS else value[selected]
                  for key, value in self.inputs.items()}
        return inputs, self.groups, self.teaching

    def teaching_exposure(self, completed):
        """Summarize realized visits up to the checkpoint from the fixed owner schedule."""
        states = self.states[:completed].cpu()
        request = self.requests[:completed].cpu()
        count = torch.bincount(states.flatten(), minlength=len(self.provider["rows"]))
        matching = self.inputs["nominal"].cpu()[states, request]
        nominal = torch.bincount(states[matching], minlength=len(count))
        teaching = self.inputs["teaching"].cpu()
        targets = self.inputs["targets"].cpu()
        visits = []
        for index, (owner, split, depth) in enumerate(self.provider["rows"]):
            if split != "fit" or depth < 0:
                continue
            pairs = [dict(request=priority, action=slot, movers=int((targets[index, slot].norm(dim=-1) > 0).sum()),
                          weight=float(teaching[index, priority, slot])) for priority, slot in
                     torch.nonzero(teaching[index]).tolist()]
            visits.append(dict(owner=owner, depth=depth, visits=int(count[index]), nominal=int(nominal[index]),
                               active_visits=int(nominal[index]) if self.teaching and pairs else 0, pairs=pairs))
        return dict(completed=completed, enabled=self.teaching, states=visits)


def predict(model, inputs, groups):
    return model(inputs["edges"], inputs["slope"], inputs["overlap"], inputs["benefit"], inputs["signed"],
                 inputs["guard"], inputs["xy"], groups, inputs["allowed"], present=inputs["present"])


def utilities(inputs):
    relief = torch.einsum("bap,bqkp->bqak", inputs["observations"], inputs["benefit"])
    return field_gain(inputs["signed"], inputs["guard"], relief)


def correction_loss(moves, inputs):
    """The shared recorder averages over scheduled bases. Recover the exact weighted batch ratio."""
    weights = inputs["teaching"] * inputs["nominal"][:, None, None]
    ids = inputs["group_ids"][:, None].expand_as(weights)
    errors = motion_error(moves, ids, inputs["targets"])
    numerator = (weights * errors).sum((1, 2))
    return len(weights) * numerator / weights.sum().clamp_min(1.e-12), weights.sum((1, 2)) > 0


def objective(model, batch):
    inputs, groups, teaching = batch
    logits, moves, response = predict(model, inputs, groups)
    group, motion, helpful = competitive_imitation(
        logits, moves, utilities(inputs), inputs["valid"], inputs["group_ids"], inputs["targets"])
    prediction = inputs["design"].flatten(2) @ response.transpose(2, 3).flatten(1, 2)
    error = F.smooth_l1_loss(prediction.asinh(), inputs["observations"].asinh(), reduction="none").mean(-1)
    valid = inputs["valid"]
    observed = (error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    terms = {"group": (group.mean(1), helpful.any(1)), "motion": (motion.mean(1), helpful.any(1)),
             "response": (observed, valid.any(-1))}
    if teaching:
        terms["teaching"] = correction_loss(moves, inputs)
    return terms


@torch.no_grad()
def diagnostics(model, data, epoch):
    """Record matched fixed-shape comparisons on both priorities, roots and later states."""
    model.eval()
    panels = {}
    for split in ("monitoring", "training_diagnostic"):
        device = data.groups.device
        indices = torch.arange(data.size(split), device=device)
        inputs, groups, _ = data.batch(split, indices, epoch=epoch, device=device)
        scores, moves, _ = predict(model, inputs, groups)
        weights, support, helpful = competitive_targets(utilities(inputs), inputs["valid"],
                                                       inputs["group_ids"], scores.size(-1))
        target = torch.zeros_like(scores).scatter_add_(2, inputs["group_ids"][:, None].expand_as(weights), weights)
        choices = scores.topk(min(4, scores.size(-1)), dim=-1).indices
        first = choices[..., :1]
        best = moves.gather(2, first[..., None, None].expand(-1, -1, -1, 2, 2)).squeeze(2)
        panels[split] = dict(rows=data.selection[split].tolist(), groups=groups[choices].tolist(),
                             first_motion=best.tolist(), useful_request=helpful.tolist(),
                             valid_actions=inputs["valid"].sum(1).tolist(), observed_groups=support.sum(1).tolist(),
                             top_four_mass=target.gather(2, choices).sum(-1).tolist())
    return {"fixed_requests": panels}


def verify_recovery(left, right):
    """Compare two independently produced runs without re-executing a training step."""
    from honf_runtime.compat import load_trusted_checkpoint
    from .local_training import _equal_tree
    for name in ("metrics/history.csv", "metrics/validation.csv"):
        if (left / name).read_bytes() != (right / name).read_bytes():
            raise ValueError(f"Recorded loss columns or values differ in {name}")
    for name in ("configs/resolved_config.json", "configs/provider.json", "configs/metric_definitions.json"):
        if json.loads((left / name).read_text()) != json.loads((right / name).read_text()):
            raise ValueError(f"Recording semantics differ in {name}")
    states = [load_trusted_checkpoint(run / "checkpoints/latest.pt") for run in (left, right)]
    if not _equal_tree(*states):
        raise ValueError(f"Recovery mismatch in {[k for k in states[0] if not _equal_tree(states[0][k], states[1][k])]}")
    for run in (left, right):
        for suffix in ("", "_initial", "_paused"):
            for extension, magic in (("png", b"\x89PNG"), ("pdf", b"%PDF")):
                path = run / f"plots/training/loss_curves{suffix}.{extension}"
                with path.open("rb") as handle:
                    if handle.read(len(magic)) != magic:
                        raise ValueError(f"Invalid curve {path}")
    return dict(epoch=states[0]["epoch"], all_state_equal=True, tables_equal=True,
                curves_checked=True, counters=states[0]["counters"])

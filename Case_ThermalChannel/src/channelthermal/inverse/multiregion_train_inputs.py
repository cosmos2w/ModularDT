"""Device-resident FIT training panels with a deterministic per-root request rotation."""

from graphlib import TopologicalSorter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from honf_inverse_core.assembly.multiregion_network import CONFIGURATIONS
from honf_inverse_core.assembly.multiregion_support import update_history
from .local_assembly import MEMBER_LOW
from .multiregion_dataset import read_json
from .multiregion_inputs import DIMENSIONS, make_support
from .multiregion_requests import keyed
from .transport_geometry import MEMBER_RANGE

DECISION_STAGES = ("proposal", "scale", "safe")
ALLOWANCE_DEFINITION = "training_read_allowance"
HISTORY_DEFINITION = "adaptive_prefix_history"


def load_support(bank, device):
    return make_support(read_json(Path(bank) / "normalization.json"), device)


def _select(table, index, keys=None):
    return {name: table[name].index_select(0, index) for name in (table if keys is None else keys)}


def _history_step(model, previous, observed, history):
    from .multiregion_forecast import _known_eligibility

    motion = observed["members"][..., :model.axes] - previous["members"][..., :model.axes]
    commands = motion.detach().cpu().numpy()
    members = previous["members"][..., :model.axes].detach().cpu().numpy().astype(np.float64)
    members = members * MEMBER_RANGE + MEMBER_LOW
    active = previous["active"].detach().cpu().numpy()
    valid = previous["valid"].detach().cpu().numpy()
    # The predicted history uses the intersection with prior-valid sites.
    known = np.concatenate([
        _known_eligibility(
            SimpleNamespace(members=layout[keep], valid=mask, fluid=np.ones(len(mask), dtype=bool)),
            command[None, keep], np.ones(1, dtype=bool),
        )
        for layout, command, keep, mask in zip(members, commands, active, valid, strict=True)
    ])
    before = model.encode_state(previous)
    forecast = model.predict(before, motion[:, None], torch.as_tensor(known, device=motion.device)[:, None])
    projected = model.support.reduce_error(
        forecast.teacher_next[:, 0], before.values, forecast.next_valid[:, 0] & before.valid,
    )
    measured = model.support.reduce_error(observed["values"], before.values, observed["valid"] & before.valid)
    return update_history(history, measured.values - projected.values, measured.valid & projected.valid)


class TrainingInputs:
    """An epoch samples one primary request and one common visited base per participating root."""

    def __init__(self, bank, configuration, seed, device, *, saved_provider=None):
        meta = read_json(bank / "bank.json")
        self.recipe = recipe = CONFIGURATIONS[configuration]
        self.seed = seed
        self.normalization = meta["normalization"]
        self.support = load_support(bank, device)
        self.dimensions = DIMENSIONS
        if recipe.stage == "proposal":
            statistics = torch.load(bank / "edit_statistics.pt", weights_only=True, map_location="cpu")
            self.occlusion = statistics["occlusion_cost"].to(device)
        self.device = device
        data = torch.load(bank / "tensors.pt", weights_only=True, mmap=True, map_location="cpu")
        self.tables = {table: {k: v.to(device) for k, v in items.items()} for table, items in data.items()}
        self.tables["inputs"]["shuffle_index"] = self.tables["inputs"]["shuffle_index"][:, seed].contiguous()
        records, panel = meta["records"], meta["panel"]
        main = list(panel["training"])
        if recipe.stage == "response":
            main.extend(panel["factual"])
        histories = recipe.stage in ("response", "finite", "proposal") and not recipe.horizon
        self.visits = [group for group in panel["visited"] if group] if histories else []
        self.main = main
        if self.visits:
            width = max(map(len, self.visits))
            visits = torch.zeros((len(self.visits), width), dtype=torch.long)
            for i, options in enumerate(self.visits):
                visits[i, :len(options)] = torch.tensor(options)
            self.visit_matrix = visits
            self.visit_phase = torch.tensor([keyed("visit", seed, records[g[0]]["root"]) for g in self.visits])
            self.visit_count = torch.tensor(list(map(len, self.visits)))
        training_diag = panel["training_diagnostic"][:]
        if recipe.stage == "response":
            training_diag.extend(panel["factual_diagnostic"])
        self.indices = {
            "monitoring": torch.tensor(panel["monitoring"]),
            "training_diagnostic": torch.tensor(training_diag),
            "training": torch.tensor(main + [group[0] for group in self.visits]),
        }
        self.tables["inputs"]["phase"] = torch.tensor(
            [keyed("request", row["root"], row["base"]) for row in records], device=device,
        )
        self.provider = {
            "membership": {name: [records[k]["base"] for k in idx.tolist()] for name, idx in self.indices.items()},
            "bank": str(bank / "bank.json"), "teacher": meta["teacher"], "seed": seed,
            "extra_teacher_draws": 4 if recipe.stage == "response" else 0,
            "physical_direct": recipe.physical_data if recipe.stage == "response" else "all_measured",
            "sample_rule": "Keyed request phase plus completed epoch modulo count. Keyed visited phase rotates one "
                           "previously measured state per root. Internal diagnostics use the fixed zero phase.",
            "rotating_visits": bool(self.visits), "factual_teacher_only": recipe.stage == "response",
            "unique_motion_records": meta["motions"], "unique_requests": meta["requests"],
        }
        self.minimum_reads = 2 if recipe.horizon or recipe.stage == "safe" else 1
        self.rotate_allowance = recipe.stage in DECISION_STAGES and (
            saved_provider is None or ALLOWANCE_DEFINITION in saved_provider
        )
        if self.rotate_allowance:
            self.provider[ALLOWANCE_DEFINITION] = (
                f"On training roots, add floor((epoch - 1) / 24) to the saved request phase, "
                f"take modulo {9 - self.minimum_reads}, then add {self.minimum_reads}. "
                "Visited states and fixed panels keep the allowance from their recorded depth."
            )
        self.replay_adaptive_history = recipe.stage == "proposal" and recipe.adaptive and not recipe.horizon and (
            saved_provider is None or HISTORY_DEFINITION in saved_provider
        )
        self.error_histories = None
        self.last_epoch = None

    def size(self, split):
        return len(self.indices[split])

    def _indices(self, split, indices, epoch):
        if split == "training" and self.visits and epoch != self.last_epoch:
            row = (self.visit_phase + epoch - 1) % self.visit_count
            self.indices[split][len(self.main):] = self.visit_matrix[torch.arange(len(self.visits)), row]
            self.last_epoch = epoch
        return self.indices[split][indices].to(self.device)

    def _observation(self, indices):
        features = _select(self.tables["inputs"], indices, (
            "members", "active", "free", "mass", "shares", "shuffle_index", "node",
        ))
        fields = self.tables["fields"]
        nodes = features.pop("node")
        return dict(features, values=fields["teacher"][nodes], valid=fields["valid"][nodes])

    @torch.no_grad()
    def replay_history(self, model, rows, *, batch_size=32):
        """Compute each necessary predecessor edge once using recorded public observations."""
        inputs = self.tables["inputs"]
        previous = inputs["previous"].tolist()
        visited = inputs["visited"].tolist()
        pending = set(rows)
        graph = {}
        while pending:
            row = pending.pop()
            parents = (previous[row],) if visited[row] else ()
            graph[row] = parents
            pending.update(parent for parent in parents if parent not in graph)
        order = TopologicalSorter(dict(sorted(graph.items())))
        order.prepare()
        histories = model.support.positions.new_zeros((len(previous), model.support.rows, model.support.outputs))
        depths = torch.zeros(len(previous), dtype=torch.long, device=self.device)
        while order.is_active():
            ready = order.get_ready()
            transitions = [row for row in ready if graph[row]]
            if transitions:
                for children in torch.as_tensor(transitions, device=self.device).split(batch_size):
                    parents = inputs["previous"][children]
                    histories[children] = _history_step(
                        model, self._observation(parents), self._observation(children), histories[parents],
                    )
                    depths[children] = depths[parents] + 1
            order.done(*ready)
        return histories, depths

    def initialize_history(self, model):
        rows = [row for group in self.visits for row in group]
        self.error_histories, _ = self.replay_history(model, rows)
        self.provider[HISTORY_DEFINITION] = (
            "Replay the full recorded predecessor prefix with the frozen response and paid HONF observations. "
            "Start at zero and retain 0.7 of prior history plus 0.3 of the squared standardized error capped at 9 "
            "on common eligible rows. Unavailable rows retain their prior history."
        )

    def batch(self, split, indices, *, epoch, device):
        index = self._indices(split, indices, epoch)
        data = _select(self.tables["inputs"], index)
        phase = data.pop("phase")
        draw = (phase + (epoch - 1 if epoch else 0)) % data.pop("request_count")
        request = _select(self.tables["requests"], data.pop("request_begin") + draw)
        labels = _select(self.tables["labels"], data.pop("target_begin") + draw)
        x = self.tables["fields"]
        nodes, child = data.pop("node"), data.pop("child")
        access = data.pop(self.recipe.physical_data)
        if self.recipe.stage != "response" or split == "monitoring":
            access = data["motion_valid"]
        member_keys = ("members", "active", "free", "mass", "shares", "shuffle_index")
        batch = {k: data[k] for k in member_keys}
        batch.update(request)
        batch.update(labels)
        batch.update(
            values=x["teacher"][nodes], valid=x["valid"][nodes],
            physical_base=x["reference"][nodes], physical_base_valid=x["ref_valid"][nodes],
        )
        for key in ("motion", "motion_valid", "family", "wider", "distance", "rectangles", "rectangle_valid"):
            batch[key] = data[key]
        if self.recipe.stage == "response":
            # Every arm sees the same measured teacher children, including the complement
            # of the 24 selected physical labels. Rotate the extra teacher-only trials.
            available = data["extra_count"][:, None]
            delta = torch.arange(4, device=device)
            offset = (4 * max(0, epoch - 1) + phase[:, None] + delta) % available.clamp_min(1)
            extra = data["extra_child"].gather(1, offset)
            child = torch.cat((child, extra), 1)
            extras = data["extra_motion"].gather(1, offset[:, :, None, None].expand(-1, -1, 12, 3))
            batch["motion"] = torch.cat((batch["motion"], extras), 1)
            batch["motion_valid"] = torch.cat((batch["motion_valid"], delta < available), 1)
            access = torch.nn.functional.pad(access, (0, 4))
            for k in ("candidate_cost", "candidate_cost_valid", "distance"):
                batch[k] = torch.nn.functional.pad(batch[k], (0, 4))
            batch["candidate_cost_valid"] &= access
        if self.recipe.stage == "scale":
            gap = data["gap_index"]
            batch["gap_motion"] = data["motion"].gather(1, gap[:, :, None, None].expand(-1, -1, 12, 3))
        batch.update(teacher_next=x["teacher"][child], teacher_next_valid=x["valid"][child],
                     physical_next=x["reference"][child],
                     physical_next_valid=x["ref_valid"][child] & access[..., None, None])
        batch["next_valid"] = batch["teacher_next_valid"]
        if self.recipe.stage == "proposal":
            batch["occlusion_cost"] = self.occlusion.expand(len(nodes), -1, -1)
        if self.error_histories is not None:
            batch["history"] = self.error_histories[index]
        elif (not self.replay_adaptive_history and self.recipe.stage == "proposal" and self.recipe.adaptive
              and not self.recipe.horizon and split == "training"):
            # Continue older adaptive fits under their saved single-transition rule.
            batch["previous"] = self._observation(data["previous"])
            batch["visited"] = data["visited"]
        allowance = (8 - data["depth"]).clamp(1, 8)
        if self.rotate_allowance and split == "training":
            rotation = (phase + (epoch - 1) // 24) % (9 - self.minimum_reads) + self.minimum_reads
            root = data["depth"].eq(0) & ~data["visited"]
            allowance = torch.where(root, rotation, allowance)
        batch["remaining_reads"] = allowance.float()
        return batch


def prepare_multiregion_data(bank, configuration, seed, device, *, saved_provider=None):
    return TrainingInputs(Path(bank), configuration, seed, device, saved_provider=saved_provider)

"""FIT-only instruction and independent on-policy paths with detached native feedback."""

from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache

import numpy as np
import torch

from honf_inverse_core.assembly.transport_network import MEMBER
from honf_inverse_core.assembly.transport_objective import Reference, group_credit, local_loss

from .transport_data import TransportGroup
from .transport_inference import attempt, sample
from .transport_observations import SPAN, ThermalObservations, VisibleState


def validation_groups(panel):
    result = []
    for item in panel.validation:
        first, second = item.stream_seeds(0), item.stream_seeds(1)
        result.append(TransportGroup(item.request, item.request_id, "broad", *zip(first, second, strict=True)))
    if len(result) != 39:
        raise ValueError("Expected exactly 39 fixed held-source requests")
    return tuple(result)


def _pair_indices(groups):
    paired = defaultdict(list)
    for i, group in enumerate(groups):
        if group.pair_id is not None:
            paired[group.pair_id].append(i)
    return list(paired.values())


def _before(path, stage):
    """A terminal-cost proxy at the observed state, before the current action."""
    if stage >= len(path.states):
        return False, 4.0, None
    state = path.states[stage]
    return state.measured.success, state.measured.cost, state.members / SPAN


def _baselines(paths, references, pairs, horizon):
    # The other complete draw is independent conditional on the public key. Both
    # pre-action band results are independent of this stage's fresh innovations.
    baseline = np.zeros((len(paths), horizon))
    for stage in range(horizon):
        before = [_before(p, stage) for p in paths]
        for j, path in enumerate(paths):
            if stage >= len(path.actions):
                continue
            met, task, record = before[j]
            baseline[j, stage] = 0.5 * (task + 0.5 * (path.initial_pass and not met))
            reference = references[j // 2]
            if reference.groups > 1:
                other = paths[j ^ 1]
                terminal = None if other.failure else other.members / SPAN
                baseline[j, stage] += 0.2 * (reference.kernel(record, terminal) - reference.mean(record))
        for near, far in pairs:
            for replicate in range(2):
                i, j = near * 2 + replicate, far * 2 + replicate
                baseline[[i, j], stage] += 0.25 * (not (before[i][0] and before[j][0]))
    return baseline


def score_paths(paths, groups, references, horizon, *, training):
    count = len(groups)
    costs = np.array([path.cost for path in paths]).reshape(count, 2)
    passed = np.array([path.passed for path in paths]).reshape(count, 2)
    scores, coefficients = zip(
        *(
            ref.score(*(p.members / SPAN if not p.failure else None for p in paths[2 * i : 2 * i + 2]))
            for i, ref in enumerate(references)
        )
    )
    pairs = _pair_indices(groups)
    terms, credit = group_credit(costs, passed, pairs, np.array(coefficients), scores)
    terms.update(
        eligible=sum(r.groups > 1 for r in references),
        passes=int(passed.sum()),
        draws=len(paths),
        failures=sum(bool(p.failure) for p in paths),
        calls=sum(len(p.states) for p in paths),
        groups=count,
        initial=sum(int(p.initial_pass) for p in paths),
        broken=sum(int(p.initial_pass and not p.passed) for p in paths),
        movement=np.mean([p.motion("movement") for p in paths]),
        correction=np.mean([p.motion("correction") for p in paths]),
        terminal=np.mean([p.task for p in paths]),
    )
    if not training:
        if pairs:
            raise ValueError("Held validation must contain independent, unpaired public keys")
        del terms["pair"]
        return terms, None, {}
    baseline = _baselines(paths, references, pairs, horizon)
    advantages = credit.reshape(-1, 1) - baseline
    actions = [a for p in paths for a in p.actions]
    grouped = defaultdict(list)
    for index, path in enumerate(paths):
        grouped[groups[index // 2].family].extend(advantages[index, : len(path.actions)])
    if actions:
        logp = torch.stack([a.log_density for a in actions])
        values = np.concatenate([advantages[j, : len(p.actions)] for j, p in enumerate(paths)])
        surrogate = torch.dot(logp, logp.new_tensor(values)) / count
    else:
        surrogate = 0.0
    terms.update(
        actions=len(actions),
        pairs=len(pairs),
        solves=sum(a.move.solves for a in actions),
        zero=sum(int(a.move.zero) for a in actions),
        projected=sum(int(a.correction > 1e-14) for a in actions),
        noise_square=sum(float(np.mean((a.sample - a.mean) ** 2)) for a in actions),
        mean_square=sum(float(np.mean(a.mean**2)) for a in actions),
        read_seconds=sum(s.seconds for p in paths for s in p.states),
        solve_seconds=sum(a.move.solve_seconds for a in actions),
    )
    return terms, surrogate, grouped


class TransportProvider:
    """The only stateful stochastic inputs are the private sampling and local-mode streams."""

    def __init__(self, data, panel, reader, config):
        self.data, self.reader, self.config = data, reader, config
        self.reference = lru_cache(maxsize=4096)(self.reference)
        self.encoder = ThermalObservations(data.compiler, data.normalization)
        self.validation = validation_groups(panel)
        self.requests, self.local, self.modes = [
            np.random.default_rng(seed) for seed in np.random.SeedSequence(config["input_seed"]).spawn(3)
        ]
        self.exposures = Counter()
        self.completed = 0
        self.qualification = config["qualification_start"] is not None
        self.examples = []

    def state_dict(self):
        return {
            "requests": self.requests.bit_generator.state,
            "local": self.local.bit_generator.state,
            "modes": self.modes.bit_generator.state,
            "exposures": dict(self.exposures),
            "completed": self.completed,
            "baseline": "before_action_and_independent_replicate",
            "accumulation": "complete_epochs",
        }

    def load_state_dict(self, state):
        for name in ("requests", "local", "modes"):
            getattr(self, name).bit_generator.state = state[name]
        self.exposures = Counter(state["exposures"])
        self.completed = state["completed"]

    def reference(self, request):
        records, weights, groups = self.data.reference(request)
        scales = self.data.normalization["kernel"]
        return Reference(tuple(r / SPAN for r in records), weights, groups, scales["inner"], scales["outer"])

    def instruction(self, model, examples, device):
        examples = [item for item in examples if item.weight > 0]
        if not examples:
            return next(model.parameters()).sum() * 0.0, 0.0
        states = [
            VisibleState(
                item.request,
                item.members,
                item.observation,
                self.encoder.measure(item.request, item.observation),
                np.zeros_like(item.members),
                np.ones_like(item.members, bool),
                0,
            )
            for item in examples
        ]
        batch = self.encoder.batch(states, device)
        mode = self.modes.standard_normal((len(examples), model.spec.mode_dim))
        mean, _ = model(
            batch,
            torch.as_tensor(mode, dtype=torch.float32, device=device),
            0,
            expose_reads=self.config["configuration"] == MEMBER,
        )
        target = np.zeros(tuple(mean.shape), dtype=np.float32)
        for i, item in enumerate(examples):
            target[i, : len(item.members)] = item.target
        weights = np.array([item.weight for item in examples])
        return local_loss(mean, mean.new_tensor(target), batch.free, mean.new_tensor(weights)), weights.sum()

    def epoch(self, model, epoch, device, optimizer=None):
        training = optimizer is not None
        model.train(training)
        config = self.config
        # A technical fixture visits the declared curriculum ages without claiming prior learning.
        age = epoch + (config["qualification_start"] or 0)
        groups = config["groups_per_epoch"]
        weight = config["local_weight"][next(i for i, end in enumerate(config["curriculum_ends"]) if age <= end)]
        if training:
            batches = self.data.sample_epoch(age, self.requests, groups_per_epoch=groups)
            examples = self.data.local_epoch(age, self.local)
            if len(examples) != 351:
                raise ValueError("The local curriculum must visit every FIT state once")
            slices = np.array_split(np.arange(len(examples)), len(batches))
            total_weight = sum(x.weight for x in examples)
            self.examples.clear()
        else:
            batches = [self.validation[i : i + 8] for i in range(0, len(self.validation), 8)]
            groups = len(self.validation)
        row = Counter()
        variation = defaultdict(list)
        for index, batch in enumerate(batches):
            if training:
                optimizer.zero_grad(set_to_none=True)
            paths = [
                attempt(self.data.compiler, model.spec, group.request, seeds)
                for group in batch
                for seeds in zip(
                    group.source_seeds, group.mode_seeds, group.action_seeds, group.solver_seeds, strict=True
                )
            ]
            sample(model, self.encoder, self.reader, paths, config["configuration"])
            refs = [self.reference(group.request) for group in batch]
            terms, surrogate, diagnostics = score_paths(paths, batch, refs, len(model.spec.ranges), training=training)
            for key, value in terms.items():
                if key in ("task", "kernel", "pair", "movement", "correction", "terminal"):
                    value *= len(batch) / groups
                row[key] += value
            if not training:
                continue
            local = [examples[i] for i in slices[index]]
            loss, mass = self.instruction(model, local, device)
            # Four equal optimizer batches. Each local visit has its exact epoch-normalized weight.
            local_share = loss * (mass / total_weight)
            objective = surrogate + weight * len(batches) * local_share
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"], error_if_nonfinite=True)
            row["local"] += float(local_share.detach())
            row["gradient_norm"] += float(norm) / len(batches)
            row["route_gradient"] += float(model.exchanges[0].route.weight.grad.norm()) / len(batches)
            row["head_gradient"] += float(model.action[-1].weight.grad.norm()) / len(batches)
            optimizer.step()
            for key, values in diagnostics.items():
                variation[key].extend(values)
            for group in batch:
                self.exposures[group.key] += 1
                row[group.family] += 1
            if not self.qualification:
                for group, first, second in zip(batch, paths[::2], paths[1::2], strict=True):
                    for path in (first, second):
                        self.examples.append((group.key, path))
            else:
                self.examples.append(
                    {
                        "keys": [asdict(g) for g in batch],
                        "locals": [x.state_id for x in local],
                        "weights": [x.weight for x in local],
                        "actions": [[a.sample for a in path.actions] for path in paths],
                        "members": [[s.members for s in path.states] for path in paths],
                    }
                )
        row.update(epoch=epoch, age=age)
        if training:
            self.completed = epoch
            row.update(
                local_weight=weight,
                case_visits=len(examples),
                power_only=sum(int(x.power_only) for x in examples),
                optimizer_updates=len(batches),
                learning_rate=optimizer.param_groups[0]["lr"],
            )
            for name in ("broad", "magnitude", "joint"):
                row[name + "_variance"] = float(np.var(variation[name])) if variation[name] else None
                row[name] = row[name]
            for name in ("noise", "mean"):
                row[name + "_rms"] = np.sqrt(row.pop(name + "_square") / max(1, row["actions"]))
        return dict(row)

    def save_actions(self, run, epoch):
        """Retain all sampled decisions separately from checkpoints and scalar histories."""
        target = run / "metrics/actions" / f"epoch_{epoch:04d}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        paths = [p for _, p in self.examples]
        shape = len(paths), len(paths[0].noise), max(p.request.count for p in paths), len(SPAN)
        arrays = {key: np.full(shape, np.nan, np.float32) for key in ("mean", "sample")}
        states = np.full((shape[0], shape[1] + 1, *shape[2:]), np.nan, np.float64)
        calls = np.zeros(states.shape[:2], np.int32)
        for i, path in enumerate(paths):
            for k, action in enumerate(path.actions):
                for name, rows in arrays.items():
                    rows[i, k, : path.request.count] = getattr(action, name)
            for state in path.states:
                states[i, state.stage, : path.request.count] = state.members
                calls[i, state.stage] = state.observation.work["native_union_rows"]
        with target.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(
                stream,
                **arrays,
                states=states,
                native_union_rows=calls,
                keys=[key for key, _ in self.examples],
                failures=[p.failure or "" for p in paths],
            )
        target.with_suffix(".tmp").replace(target)
        self.examples.clear()

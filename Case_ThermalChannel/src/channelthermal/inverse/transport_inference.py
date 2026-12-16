"""Public Thermal transport inference. Loading a policy never opens its private training bank."""

from pathlib import Path

import numpy as np
import torch

from honf_inverse_core.assembly.transport_network import MemberTransport, TransportSpec
from honf_inverse_core.assembly.transport_sampling import Attempt, rollout
from honf_runtime.compat import load_trusted_checkpoint

from .local_assembly import ThermalLocalCompiler
from .transport_geometry import TransportGeometry
from .transport_observations import SPAN, ThermalObservations, VisibleState


def restore_policy(checkpoint, round1_root, device, *, expected_epoch=None):
    state = load_trusted_checkpoint(checkpoint)
    if expected_epoch is not None and state.get("epoch") != expected_epoch:
        raise ValueError(f"Expected transport epoch {expected_epoch}, received {state.get('epoch')}")
    model = MemberTransport(TransportSpec(**state["spec"]))
    model.load_state_dict(state["model"])
    normalization = state["public_normalization"]
    compiler = ThermalLocalCompiler(Path(round1_root), normalization["physical"])
    encoder = ThermalObservations(compiler, normalization)
    return model.to(device).eval(), encoder, state["configuration"]


def streams(seed):
    return tuple(int(x) for x in np.random.SeedSequence(seed).generate_state(4, dtype=np.uint64))


def attempt(compiler, spec, request, seeds, *, raw_members=None, independent=False, member_ids=None, free=None):
    geometry = TransportGeometry.from_request(compiler, request, member_ids=member_ids, free=free)
    source, mode, action = seeds[:3]
    start = geometry.start(np.random.default_rng(source), raw_members=raw_members, independent=independent)
    noise = np.random.default_rng(action).standard_normal((len(spec.ranges), request.count, spec.axis_dim))
    if member_ids is not None:
        # A supplied layout may be reordered. Its innovations follow persistent IDs.
        order = sorted(range(request.count), key=lambda i: str(geometry.member_ids[i]))
        noise = noise[:, np.argsort(order)]
    return Attempt(
        request,
        geometry,
        start,
        np.random.default_rng(mode).standard_normal(spec.mode_dim),
        noise,
    )


def sample(model, encoder, reader, attempts, configuration, *, dense=False, trace=False, operational=False):
    def read(paths):
        if dense:
            return [
                reader.read_dense(
                    p.members, p.request.re, requests=(p.request,), member_ids=p.geometry.member_ids, organization=True
                )[0]
                for p in paths
            ]
        return reader.read_batch(
            [p.members for p in paths],
            [p.request.re for p in paths],
            member_ids=[p.geometry.member_ids for p in paths],
            organization=True,
        )

    return rollout(
        model, encoder, attempts, configuration, read, VisibleState, SPAN, trace=trace, operational=operational
    )


def trajectory_record(path, *, observations=False):
    states = []
    for state in path.states:
        row = dict(
            stage=state.stage, members=state.members.tolist(), read_seconds=state.seconds, **state.measured.to_record()
        )
        if observations:
            obs = state.observation
            row.update(
                fields=np.where(obs.valid, obs.fields, None).tolist(),
                valid=obs.valid.tolist(),
                module_mass=obs.module_mass.tolist(),
                environment_mass=obs.environment_mass.tolist(),
                shares=obs.shares.tolist(),
            )
        states.append(row)
    actions = [
        {
            "mean": a.mean.tolist(),
            "sample": a.sample.tolist(),
            "raw": a.raw.tolist(),
            "move": a.move.to_record(),
            "movement": a.movement,
            "correction": a.correction,
            "seconds": a.seconds,
        }
        for a in path.actions
    ]
    return {
        "start": path.start.to_record(),
        "member_ids": list(path.geometry.member_ids),
        "states": states,
        "actions": actions,
        "success": path.passed,
        "initial_pass": path.initial_pass,
        "cost": path.cost,
        "failure": path.failure,
        "calls": len(states),
        "mode": path.mode.tolist(),
    }


@torch.no_grad()
def draw(model, encoder, reader, configuration, request, seed, *, initial=None, operational=False):
    request = encoder.compiler.parse(request)
    path = attempt(encoder.compiler, model.spec, request, streams(seed), **(initial or {}))
    sample(model, encoder, reader, [path], configuration, dense=True, operational=operational)
    return trajectory_record(path, observations=True)

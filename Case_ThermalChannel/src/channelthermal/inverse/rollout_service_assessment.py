"""Pair the public rollout with protected requests and account for native work."""

import fcntl
import json
import os
from dataclasses import dataclass
from pathlib import Path
from time import time_ns

import numpy as np

PRIMARY_STREAM = 20261228
PARENT_ARM = "Parent_Expanded"
RESPONSE_ARMS = (
    "Response_Original_Replay_Control",
    "Response_Root_Probe_Control",
    "Response_Visited_State",
    "Response_Visited_State_Finite",
)
SCORER_ARMS = ("Action_Immediate_Gain_Scorer", "Action_Interval_Ranker")
PROPOSER_ARMS = ("Proposal_Immediate_Improvement", "Proposal_Successful_Trajectory")
COMBINATION_ARMS = {
    "Immediate_Proposal_And_Ranker": PROPOSER_ARMS[0],
    "Trajectory_Proposal_And_Ranker": PROPOSER_ARMS[1],
}
ARMS = (PARENT_ARM, *RESPONSE_ARMS, *SCORER_ARMS, *PROPOSER_ARMS, *COMBINATION_ARMS)
FIT_ARMS = (*RESPONSE_ARMS, *SCORER_ARMS, *PROPOSER_ARMS)


@dataclass(frozen=True)
class RolloutTask:
    request_id: str
    base_id: str
    side: str
    request: object
    source_entropy: tuple
    start: np.ndarray
    raw: np.ndarray | None
    stencil: int | None

    def seeds(self, stream_entropy):
        """Vary the protected evaluation mode without changing the original source."""
        original = np.random.SeedSequence((*self.source_entropy, 0)).generate_state(4, dtype=np.uint64)
        mode = int(original[1])
        if stream_entropy:
            mode = int(np.random.SeedSequence((mode, stream_entropy)).generate_state(1, dtype=np.uint64)[0])
        return self.source_entropy, mode, int(original[2]), int(original[3])

    def identity(self, partition, stream_entropy):
        return {
            "request_id": self.request_id,
            "pair": self.base_id,
            "side": self.side,
            "family": {"joint": "joint", "single": "counterpart"}.get(self.side, "magnitude"),
            "partition": partition,
            "request": self.request.to_record(),
            "seed_entropy": [*self.source_entropy, 0],
            "mode_seed": self.seeds(stream_entropy)[1],
            "stream_entropy": stream_entropy,
            "count": self.request.count,
            "re": self.request.re,
            "stencil": self.stencil,
            "draw": 0,
        }


def load_tasks(path, compiler, partition, *, include_counterparts=False):
    """Bind the original near/far and joint requests, without their counterpart witnesses."""
    panel = json.loads(Path(path).read_text())
    if partition not in ("FIT", "DEV") or panel.get("partition", partition) != partition:
        raise ValueError("The matched assessment accepts only the declared FIT or DEV schedule")
    stencils = {pair["base_id"]: pair.get("stencil") for pair in panel.get("pairs", ())}
    tasks = []
    for row in panel["schedule"]:
        side = row["side"]
        if row.get("partition", partition) != partition:
            raise ValueError("A request belongs to a different declared partition")
        if side == "single" and not include_counterparts:
            continue
        key = row["request_id"]
        if side not in ("near", "far", "joint", "single") or not key or Path(key).name != key or key in (".", ".."):
            raise ValueError(f"Invalid matched rollout request {key}")
        request = compiler.parse(row["request"])
        entropy = row["source_seed"]
        entropy = (entropy,) if isinstance(entropy, int) else tuple(entropy)
        if not entropy or any(type(value) is not int or value < 0 for value in entropy):
            raise ValueError(f"Invalid protected source entropy for {key}")
        start = np.asarray(row["start"], dtype=float)
        raw = row.get("raw")
        raw = start if raw is True else None if raw is None or raw is False else np.asarray(raw, dtype=float)
        if start.shape != (request.count, 3) or not np.isfinite(start).all():
            raise ValueError(f"Invalid protected layout for {key}")
        tasks.append(
            RolloutTask(
                key,
                row["base_id"],
                side,
                request,
                entropy,
                start,
                raw,
                row.get("stencil", stencils.get(row["base_id"])),
            )
        )
    if not tasks or len({task.request_id for task in tasks}) != len(tasks):
        raise ValueError("A matched rollout schedule needs unique eligible request IDs")
    return tasks


def arm_options(arm, children):
    """Resolve a single declared scorer/proposer intervention for one parent seed."""
    if arm == PARENT_ARM:
        return {}
    if arm in RESPONSE_ARMS:
        return {"response": children[arm]}
    if arm in SCORER_ARMS:
        return {"scorer": children[arm]}
    if arm in PROPOSER_ARMS:
        return {"proposer": children[arm]}
    return {"proposer": children[COMBINATION_ARMS[arm]], "scorer": children[SCORER_ARMS[1]]}


class ReadQuotaReached(RuntimeError):
    """The shared assessment ledger has spent its charged-read allowance."""


class ChargedReader:
    """Charge each native read attempt before it can execute, including interrupted calls."""

    def __init__(self, reader, path, quota):
        self.reader = reader
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if quota < 1:
            raise ValueError("The native read quota must be positive")
        self.quota = quota
        self.task = None
        self.attempts = 0
        self.native_calls = 0

    def read_dense(self, *args, **kwargs):
        with self.path.open("a+b") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            length = stream.seek(0, os.SEEK_END)
            stream.seek(max(0, length - 4096))
            tail = stream.read().splitlines()
            charged = 0 if not tail else json.loads(tail[-1])["charged"]
            if charged >= self.quota:
                raise ReadQuotaReached(f"Native rollout read quota reached at {charged} attempts")
            row = {"charged": charged + 1, "task": self.task, "pid": os.getpid(), "unix_ns": time_ns()}
            stream.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        self.attempts += 1
        observation, receipt, dense = self.reader.read_dense(*args, **kwargs)
        self.native_calls += receipt["work"]["native_field_calls"]
        return observation, receipt, dense

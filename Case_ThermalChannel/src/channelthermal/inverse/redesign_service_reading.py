"""Charge and capture fresh Thermal observations in the live redesign service."""

import fcntl
import json
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, time_ns

import numpy as np

from .response_motion_terms import number_records
from .rollout_service_assessment import ReadQuotaReached


@dataclass(frozen=True)
class ReadTicket:
    members: np.ndarray
    request: object
    member_ids: tuple
    key: str


@dataclass(frozen=True)
class PaidRead:
    observation: object
    receipt: dict
    failure: str | None = None


class ServiceReader:
    """One persistent per-scene budget shared by historical and current services."""

    def __init__(self, reader, *, mode="authoritative_dense", ledger=None, quota=None):
        if mode not in ("authoritative_dense", "batched_dense"):
            raise ValueError("Choose one of the full-grid live read modes")
        if quota is not None and quota < 1:
            raise ValueError("The read quota must be positive")
        self.reader = reader
        self.mode = mode
        self.path = None if ledger is None else Path(ledger)
        self.quota = quota
        self.task = None
        self.dense_attempts = 0
        self.sparse_attempts = 0
        self.dispatches = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def _charge(self, keys, mode):
        keys = tuple(keys)
        if self.path is None:
            self._check_quota(self.dense_attempts + self.sparse_attempts, len(keys))
        else:
            with self.path.open("a+b") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                size = stream.seek(0, os.SEEK_END)
                stream.seek(max(0, size - 4096))
                lines = stream.read().splitlines()
                used = 0 if not lines else json.loads(lines[-1])["charged"]
                self._check_quota(used, len(keys))
                for index, key in enumerate(keys, used + 1):
                    record = {"charged": index, "task": key, "mode": mode, "pid": os.getpid(), "unix_ns": time_ns()}
                    stream.write((json.dumps(record, separators=(",", ":")) + "\n").encode())
                stream.flush()
                os.fsync(stream.fileno())
        if mode == "compact_public":
            self.sparse_attempts += len(keys)
        else:
            self.dense_attempts += len(keys)

    def _check_quota(self, used, additional):
        if self.quota is not None and used + additional > self.quota:
            raise ReadQuotaReached(f"{used} attempts charged, {additional} requested, {self.quota} allowed")

    def read_dense(self, *args, **kwargs):
        """Historical callers retain their dense entry point and original capture choice."""
        self._charge((self.task or kwargs.get("case_key", "historical"),), "authoritative_dense")
        started = perf_counter()
        calls = 0
        try:
            result = self.reader.read_dense(*args, **kwargs)
            calls = result[1]["work"]["native_field_calls"]
            return result
        finally:
            self.dispatches.append({
                "mode": "authoritative_dense", "seconds": perf_counter() - started,
                "attempted_scenes": 1, "returned_native_calls": calls,
            })

    def read_many(self, tickets, *, mode=None):
        mode = self.mode if mode is None else mode
        if mode == "authoritative_dense":
            results = []
            for ticket in tickets:
                self.task = ticket.key
                started = perf_counter()
                try:
                    observation, receipt, _ = self.read_dense(
                        ticket.members, ticket.request.re, requests=(ticket.request,), member_ids=ticket.member_ids,
                        case_key=ticket.key, organization=True,
                    )
                    failure = "unavailable_required_support" if observation is None else None
                    results.append(PaidRead(observation, receipt, failure))
                except ReadQuotaReached:
                    raise
                except (ValueError, RuntimeError, FloatingPointError) as exc:
                    results.append(_failed_read(exc, perf_counter() - started))
            return results
        if mode not in ("batched_dense", "compact_public"):
            raise ValueError(f"Unknown Thermal read mode {mode}")
        if not tickets:
            return []
        if any(
            term.reducer not in ("point", "difference") or any(support.kind != "point" for support in term.supports)
            for ticket in tickets for term in ticket.request.terms
        ):
            raise ValueError("Batched public reads accept only registered point and difference requests")
        started = perf_counter()
        self._charge((ticket.key for ticket in tickets), mode)
        calls = 0
        try:
            observations = self.reader.read_batch(
                [item.members for item in tickets], [item.request.re for item in tickets],
                member_ids=[item.member_ids for item in tickets], case_keys=[item.key for item in tickets],
                organization=True, native_grid=mode == "batched_dense",
            )
            if len(observations) != len(tickets):
                raise ValueError("The native reader did not return one observation per scene")
            calls = len(observations)
            result = []
            for observation, ticket in zip(observations, tickets, strict=True):
                required = {support.name for term in ticket.request.terms for support in term.supports}
                missing = sorted(key for key in required if not observation.native_support[observation.query_ids.index(key)])
                result.append(PaidRead(
                    observation,
                    {"work": observation.work, "timing_seconds": observation.timing_seconds,
                     "missing_support": missing, "batch_size": len(tickets), "mode": mode},
                    "unavailable_required_support" if missing else None,
                ))
            return result
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            return [_failed_read(exc, perf_counter() - started) for _ in tickets]
        finally:
            self.dispatches.append({
                "mode": mode, "seconds": perf_counter() - started, "attempted_scenes": len(tickets),
                "returned_native_calls": calls,
                "work": dict(self.reader.last_batch_work) if calls else {},
            })


def _failed_read(exc, seconds):
    return PaidRead(None, {
        "work": {"native_field_calls": 0}, "timing_seconds": {"total": seconds}, "missing_support": [],
        "error": f"{type(exc).__name__}: {exc}",
    }, "native_read_failed")


def observation_record(paid, members, member_ids):
    receipt = paid.receipt
    record = {
        "members": np.asarray(members).tolist(), "member_ids": list(member_ids),
        "read_seconds": receipt["timing_seconds"], "calls": receipt["work"]["native_field_calls"],
        "work": receipt["work"], "missing": receipt["missing_support"],
        "failure": paid.failure, "native_error": receipt.get("error"),
    }
    if paid.observation is None:
        return record
    observed = paid.observation
    if tuple(observed.member_ids) != tuple(member_ids) or not np.array_equal(observed.members, members):
        raise ValueError("The native observation has different physical inputs or original member IDs")
    if observed.shares is None:
        raise ValueError("Round 6 requires actual member shares, masses and availability at each paid state")
    return dict(
        record, query_ids=list(observed.query_ids), positions=observed.positions.tolist(),
        cell_indices=observed.cell_indices.tolist(), reader=observed.identity,
        fields=number_records(observed.fields), valid=observed.valid.tolist(), fluid=observed.fluid.tolist(),
        native_support=observed.native_support.tolist(), shares=number_records(observed.shares),
        module_mass=number_records(observed.module_mass), environment_mass=number_records(observed.environment_mass),
        available=observed.organization_available.tolist(),
    )


def qualify_public_reads(reader, tickets, observations, *, batch_size=2, field_tolerance=2e-5, read_tolerance=2e-5):
    """Compare the original, full-grid batch and compact paths on matched public inputs."""
    if batch_size < 1 or not tickets:
        raise ValueError("Read qualification requires tickets and a positive batch size")
    receipts = []
    for offset in range(0, len(tickets), batch_size):
        group = tickets[offset : offset + batch_size]
        native = reader.read_many(group, mode="authoritative_dense")
        for mode in ("batched_dense", "compact_public"):
            alternate = reader.read_many(group, mode=mode)
            for ticket, old, new in zip(group, native, alternate, strict=True):
                if old.failure or new.failure:
                    receipts.append({
                        "case": ticket.key, "mode": mode, "pass": False, "original_failure": old.failure,
                        "alternate_failure": new.failure,
                    })
                    continue
                original, observed = old.observation, new.observation
                exact_masks = all(np.array_equal(getattr(original, key), getattr(observed, key)) for key in (
                    "valid", "fluid", "native_support", "organization_available", "positions", "cell_indices",
                ))
                exact_ids = original.member_ids == observed.member_ids and original.query_ids == observed.query_ids
                original_measure = observations.measure(ticket.request, original)
                new_measure = observations.measure(ticket.request, observed)
                same_terms = [item["met"] for item in original_measure.terms] == [
                    item["met"] for item in new_measure.terms
                ]
                field_error = np.abs(original.fields - observed.fields) / observations.scale
                max_field_error = float(field_error[original.valid & observed.valid].max(initial=0.0))
                read_error = {
                    key: float(np.abs(getattr(original, key) - getattr(observed, key)).max(initial=0.0))
                    for key in ("shares", "module_mass", "environment_mass")
                }
                receipts.append({
                    "case": ticket.key, "mode": mode, "same_masks": exact_masks, "same_ids": exact_ids,
                    "same_term_decisions": same_terms, "max_scaled_field_error": max_field_error,
                    "max_read_errors": read_error, "original_work": old.receipt["work"],
                    "alternate_work": new.receipt["work"],
                    "pass": exact_masks and exact_ids and same_terms and max_field_error <= field_tolerance
                    and max(read_error.values()) <= read_tolerance,
                })
    return {
        "field_tolerance": field_tolerance, "read_tolerance": read_tolerance, "rows": receipts,
        "batched_dense_pass": all(row["pass"] for row in receipts if row["mode"] == "batched_dense"),
        "compact_public_pass": all(row["pass"] for row in receipts if row["mode"] == "compact_public"),
    }

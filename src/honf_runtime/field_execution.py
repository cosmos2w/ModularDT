"""Runtime-only controls for a protected native prefix and joint field training."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from importlib.util import find_spec
import json

import torch

from .run_layout import RunLayout


@dataclass(frozen=True)
class FieldExecution:
    indexed_native: bool = False
    indexed_response: bool = False
    retention: float = 0.0
    checkpoint_above_bytes: int | None = None

    def __post_init__(self):
        if type(self.indexed_native) is not bool or type(self.indexed_response) is not bool:
            raise ValueError("Indexed execution requires a boolean for each training stage.")
        from honf_forward_core.interaction_reused_member_routing.anchored import anchored_decoder_execution

        if isinstance(self.retention, str):
            raise ValueError("Specify retention as a fraction.")
        with anchored_decoder_execution(self.retention, checkpoint_above_bytes=self.checkpoint_above_bytes):
            pass  # Validate the same tile and live allocation rules used during fitting.

    @classmethod
    def for_fit(cls, settings, output, *, resume):
        """Use the last segment's policy on ordinary resume, including explicit opt-outs."""
        if settings is None and resume:
            active = RunLayout(output).read_path("active_process.json")
            if active.is_file():
                settings = json.loads(active.read_text()).get("field_runtime")
            if settings is None:  # Historical runs have no managed execution policy.
                return None
        return cls(**({} if settings is None else settings))

    def bind(self, model, device, reconstruction_epochs):
        """Constrain automatic indexing to the first-order CUDA reader it was tested on."""
        from honf_forward_core.interaction_reused_member_routing.anchored import (
            AnchoredMemberRoutingCore, anchored_decoder_execution, anchored_training_execution,
        )

        core = getattr(model, "core", None)
        eligible = (torch.device(device).type == "cuda" and isinstance(core, AnchoredMemberRoutingCore)
                    and core.context_dim == 128 and all(p.dtype == torch.float32 for p in core.parameters())
                    and find_spec("triton") is not None)

        @contextmanager
        def execute(epoch):
            indexed = self.indexed_native if epoch <= reconstruction_epochs else self.indexed_response
            with (anchored_training_execution(eligible and indexed),
                  anchored_decoder_execution(self.retention, checkpoint_above_bytes=self.checkpoint_above_bytes)):
                yield

        return execute, {"field_runtime": asdict(self), "indexed_reader_eligible": eligible}

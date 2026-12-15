"""Runtime-only controls for a protected native prefix and joint field training."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from importlib.util import find_spec
import json

import torch

from .run_layout import RunLayout


def is_staged_field_response(recipe):
    """A staged recipe keeps its initial sampling plan across horizon extensions."""
    return (recipe.get("training_profile") == "field_response"
            and "reconstruction_epochs" in (recipe.get("factual_response") or {}))


@dataclass(frozen=True)
class FieldExecution:
    indexed_native: bool = True
    indexed_response: bool = True
    retention: float = 0.0
    checkpoint_above_bytes: int | None = None
    checkpoint_above_fraction: float | None = None

    def __post_init__(self):
        if type(self.indexed_native) is not bool or type(self.indexed_response) is not bool:
            raise ValueError("Indexed execution requires a boolean for each training stage.")
        from honf_forward_core.interaction_reused_member_routing.anchored import anchored_decoder_execution

        fraction = self.checkpoint_above_fraction
        if fraction is not None:
            if type(fraction) not in (int, float) or not 0 < fraction < 1:
                raise ValueError("The allocation fraction must be strictly between zero and one.")
            if self.checkpoint_above_bytes is not None:
                raise ValueError("Choose a memory fraction or a byte cutoff, not both.")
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

    def _allocation_cutoff(self, device):
        """Estimate usable memory once per launch, outside the decoder tile loop."""
        if self.checkpoint_above_fraction is None:
            return self.checkpoint_above_bytes
        if torch.device(device).type != "cuda":
            return None
        # The CUDA free count excludes this process's allocator pool. Include
        # that pool since the live-tensor counter includes its active blocks.
        free, total = torch.cuda.mem_get_info(device)
        # Honor a lower --cuda-memory-fraction as well as other processes.
        get_limit = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        allocator_limit = int(total * get_limit(device)) if get_limit else total
        available = min(allocator_limit, free + torch.cuda.memory_reserved(device))
        return max(1, int(available * self.checkpoint_above_fraction))

    def bind(self, model, device, reconstruction_epochs):
        """Constrain automatic indexing to the first-order CUDA reader it was tested on."""
        from honf_forward_core.interaction_reused_member_routing.anchored import (
            AnchoredMemberRoutingCore, anchored_decoder_execution, anchored_training_execution,
        )

        core = getattr(model, "core", None)
        eligible = (torch.device(device).type == "cuda" and isinstance(core, AnchoredMemberRoutingCore)
                    and core.context_dim == 128 and all(p.dtype == torch.float32 for p in core.parameters())
                    and find_spec("triton") is not None)

        cutoff = self._allocation_cutoff(device)
        retention = self.retention
        if self.checkpoint_above_fraction is not None and cutoff is None:
            retention = 0.0  # No CUDA allocator available to bound automatic retention.

        @contextmanager
        def execute(epoch):
            indexed = self.indexed_native if epoch <= reconstruction_epochs else self.indexed_response
            with (anchored_training_execution(eligible and indexed),
                  anchored_decoder_execution(retention, checkpoint_above_bytes=cutoff)):
                yield

        return execute, {"field_runtime": asdict(self), "indexed_reader_eligible": eligible,
                         "resolved_retention": retention, "resolved_checkpoint_above_bytes": cutoff}

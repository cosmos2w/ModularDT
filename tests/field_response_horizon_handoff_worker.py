"""CPU subprocess worker for field-response horizon and averaging recovery."""
import json
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

import honf_runtime.unified_training as runtime
from tests.test_unified_csv_recording import CsvToyProvider
from tools.relation_anchored_train import engine_for


class Provider(CsvToyProvider):
    def __init__(self):
        super().__init__()
        self.schedule = runtime.ScheduleSpec(peak_lr=3e-4, warmup_start_lr=3e-4,
            warmup_epochs=0, hold_through_epoch=1000, total_epochs=2000, final_lr=3e-5)

    def identity_payload(self):
        return {**super().identity_payload(), 'training': {'optimizer_schedule': asdict(self.schedule)}}

    def optimizer_groups(self, model, arm, stage):
        return tuple(replace(group, schedule=self.schedule)
                     for group in super().optimizer_groups(model, arm, stage))

    def predict_native(self, model, scene, receivers, execution_mode, phase, epoch, temperature):
        jitter = (random.random() + float(np.random.random()) + float(torch.rand(()))) * 1e-4
        return model(scene) + jitter, None


def main():
    recipe_path, output, horizon, stop, resume = sys.argv[1:]
    output, horizon = Path(output), int(horizon)
    if resume == '-':
        recipe = json.loads(Path(recipe_path).read_text())
        runtime._atomic_json(output / 'configs/resolved_config.json', recipe)
    else:
        recipe = json.loads((output / 'configs/resolved_config.json').read_text())
    random.seed(123); np.random.seed(123); torch.manual_seed(123)
    engine = engine_for(recipe, device='cpu', execution_horizon=horizon if horizon > 2000 else None)
    config = replace(engine.config, microbatch_cases=5, effective_cases=5, monitor_every=100,
                     latest_every=None, curve_every=None, progress_enabled=False)
    runtime._render_loss_curves = lambda *args, **kwargs: None
    runtime.TrainingEngine(config, device='cpu').fit(nn.Linear(1, 1), Provider(), output,
        identity={'workflow': 'relation_anchored_case_training_v1', 'recipe': recipe},
        arm='adaptive_detail', stop_after=int(stop), resume_checkpoint=None if resume == '-' else 'latest',
        allow_horizon_extension=resume != '-')


if __name__ == '__main__':
    main()

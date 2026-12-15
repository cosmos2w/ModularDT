#!/usr/bin/env python3
"""Run the staged field trainer with six synthetic TRAIN scenes and two fields.

The native fixture supplies the predictor, absolute targets and optimizer.
This adapter declares physical conditions and matches observed locations.
"""
from dataclasses import replace

import numpy as np
import torch

from relation_anchored_train import main
from honf_runtime.observation_response_fixture import (
    AnalyticJointModel, AnalyticNativeProvider, _coordinates, _number, _reference,
)


def conditions(case_id):
    setting, layout = divmod(_number(case_id), 3)
    return dict(layout=layout, setting=setting, frame="analytic_fixture_xyz")


class FieldModel(AnalyticJointModel):
    def scene(self, case_id):
        # All operating states of a layout use identical physical members.
        values = conditions(case_id)
        scene = super().scene(f"fixture_{values['layout']}")
        controls = scene.operating_features.new_tensor([[values["setting"], 0.]])
        return replace(scene, scene_key=str(case_id), operating_features=controls)


class FieldReader(AnalyticNativeProvider):
    training_output_policy = "csv_v3"

    def factual_binding(self, *, sample_count, seed):
        return AlignedFields(self, sample_count, seed)

    def training_column_definitions(self):
        return {"work_counts.native_queries": dict(dtype="float", unit="queries",
                    meaning="Native physical locations evaluated during this epoch")}


class AlignedFields:
    native_views = (0, 1)  # The two reads already supervised by the native loss.

    def __init__(self, reader, sample_count, seed):
        self.count, self.seed = sample_count, seed
        self.fields = [dict(name=f"field_{i}", unit="1") for i in range(reader.width)]
        self.deck = dict(
            inputs={key: dict(source_partition="train", conditions=conditions(key))
                    for key in reader.epoch_cases(1, reader.seed)},
            changes=dict(operating=["setting"], structural=["layout"]),
        )

    def identity_payload(self):
        return dict(schema="analytic_common_prefix_v1", deck=self.deck, fields=self.fields,
                    native_views=list(self.native_views), measure="uniform common locations")

    def train_observations(self):
        # Fit scales once from all original TRAIN observations, before pairing.
        for key in self.deck["inputs"]:
            xyz = _coordinates(key)
            values = _reference(key, xyz, len(self.fields))
            for spec, column in zip(self.fields, values.T):
                yield dict(**spec, source_partition="train", values=column, masses=np.ones(len(xyz)))

    def example(self, model, record, *, epoch):
        keys = record["left"], record["right"]
        left, right = map(_coordinates, keys)
        # Only this synthetic dataset guarantees an identical coordinate prefix.
        n = min(len(left), len(right))
        if not np.array_equal(left[:n], right[:n]):
            raise ValueError("The two observed location sets no longer align.")
        xyz = left[:n]
        if n > self.count:
            rng = np.random.default_rng([self.seed, epoch, *map(_number, keys)])
            xyz = xyz[rng.choice(n, self.count, replace=False)]
        shape = (len(xyz), len(self.fields))
        return dict(
            source_kind="observed", fields=self.fields,
            predictions=torch.stack([model.predict(k, xyz)[0] for k in keys], dim=1),
            references=np.stack([_reference(k, xyz, len(self.fields)) for k in keys]),
            common_mask=np.ones(shape, dtype=bool), masses=np.full(shape, 1. / len(xyz)),
            work_counts=dict(neural_queries=2 * len(xyz), scene_preparations=2, common_positions=len(xyz)),
        )


def build_native_reader(recipe, *, device, resume_payload):
    # This fixture has no fitted native preprocessing to restore. The engine
    # restores weights, AdamW, averaging, RNGs and both response samplers.
    model = FieldModel(recipe["fixture"]["output_dim"], recipe["seed"]).to(device)
    return model, FieldReader(recipe, model, device)


if __name__ == "__main__":
    raise SystemExit(main(factual_readers={"analytic_fixture": build_native_reader}))

"""Matched control definitions, gradient diagnostics and public relation choices."""

import pytest
import torch

from honf_inverse_core.assembly.field_fit import definitions
from honf_inverse_core.assembly.field_gradients import _term_gradients
from honf_inverse_core.assembly.field_recipes import (
    CONTROLS, DONOR_CONTROL, FOCUSED, GEOMETRY, GEOMETRY_CONTROL, NEUTRAL, ORGANIZED, QUESTION_VISIT_BRIDGE_TIME,
    REASSIGNED, REVERSAL, VELOCITY, field_recipe, public_treatment,
)


def test_public_inputs_are_independent_of_focus_and_velocity():
    from honf_inverse_core.assembly.field_encoding import CONFIGURATIONS as historical_panel
    assert len(historical_panel) == 5 and FOCUSED not in historical_panel
    for recipe in (FOCUSED, REVERSAL, VELOCITY, NEUTRAL):
        assert public_treatment(recipe) == ORGANIZED
    assert public_treatment(GEOMETRY_CONTROL) == GEOMETRY
    assert public_treatment(DONOR_CONTROL) == REASSIGNED
    assert field_recipe(ORGANIZED).focus is None
    assert field_recipe(FOCUSED).focus == "historical"
    assert field_recipe(REVERSAL).focus == field_recipe(VELOCITY).focus == "reversal"
    for recipe in CONTROLS:
        with pytest.raises(ValueError):
            field_recipe(recipe)
        assert field_recipe(recipe, VELOCITY).velocity
        assert field_recipe(recipe, FOCUSED).neutral == (recipe == NEUTRAL)
    with pytest.raises(ValueError):
        field_recipe(FOCUSED, VELOCITY)
    with pytest.raises(ValueError):
        public_treatment("unknown")


def test_velocity_reduction_preserves_old_terms_and_weights_in_order():
    historical = definitions()
    matched = definitions(velocity=True, focused=True)
    assert matched["loss_terms"][:4] == historical["loss_terms"]
    assert matched["total_accumulation_order"][-2:] == ["measured_velocity", "weak_velocity"]
    assert [item["weight"] for item in matched["loss_terms"][-2:]] == [.1 / 1.2, .02 / 1.2]
    assert "clipped_fraction" in {c["name"] for c in matched["training_columns"]}
    assert "clipped_fraction" not in {c["name"] for c in historical["training_columns"]}


def test_question_visit_bridge_times_require_paired_velocity():
    assert field_recipe(VELOCITY).bridge_time_schedule is None
    rotated = field_recipe(VELOCITY, bridge_time_schedule=QUESTION_VISIT_BRIDGE_TIME)
    assert rotated.velocity and rotated.bridge_time_schedule == QUESTION_VISIT_BRIDGE_TIME
    assert field_recipe(NEUTRAL, VELOCITY, bridge_time_schedule=QUESTION_VISIT_BRIDGE_TIME).neutral
    for configuration in (ORGANIZED, FOCUSED, REVERSAL):
        with pytest.raises(ValueError, match="requires paired velocity"):
            field_recipe(configuration, bridge_time_schedule=QUESTION_VISIT_BRIDGE_TIME)


def test_gradient_diagnostics_preserve_training_gradients_and_missing_directions():
    model = torch.nn.Linear(1, 1)
    x = model.weight.sum()
    x.backward(retain_graph=True)
    original = model.weight.grad.clone()
    result = _term_gradients(model, dict(first=x, opposing=-2*x, null=x*0),
                             dict(first=1., opposing=.25, null=1.))
    assert result["cosines"]["first_vs_opposing"] == -1.
    assert result["cosines"]["first_vs_null"] is None
    assert result["combined_norm"] == .5
    assert torch.equal(original, model.weight.grad) and model.bias.grad is None


def test_replay_terms_and_weights_are_explicit_and_opt_in():
    with pytest.raises(ValueError, match="paired velocity"):
        definitions(replay="joint")
    with pytest.raises(ValueError, match="weight"):
        definitions(velocity=True, weak_velocity_weight=float("nan"))
    replay = definitions(velocity=True, focused=True, weak_velocity_weight=1., replay="interleaved")
    assert replay["total_accumulation_order"][-3:] == ["weak_velocity", "replay_flow", "replay_velocity"]
    assert [entry["weight"] for entry in replay["loss_terms"][-3:]] == [1., 1., 1.]
    assert "preference_replay" not in definitions(velocity=True)

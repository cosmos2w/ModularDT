"""Bind conditional edit supervision independently of public relation inputs."""

from dataclasses import dataclass


ORGANIZED = "Organized_Field_Edit_Flow"
GEOMETRY = "Geometry_Field_Edit_Flow"
REASSIGNED = "Reassigned_Member_Field_Edit_Flow"
LIMITED = "Limited_Response_Field_Edit_Flow"
DERIVATIVE = "Derivative_Assisted_Field_Edit_Flow"
LEGACY = (ORGANIZED, GEOMETRY, REASSIGNED, LIMITED, DERIVATIVE)

FOCUSED = "Focused_Preference_Exposure"
REVERSAL = "Reversal_Weighted_Field_Flow"
VELOCITY = "Paired_Velocity_Field_Flow"
TEACHING = (FOCUSED, REVERSAL, VELOCITY)

SIGNED = "Signed_Receiver_Field_Flow"
NEUTRAL = "Neutral_Weak_Preference_Control"
GEOMETRY_CONTROL = "Geometry_Organization_Control"
DONOR_CONTROL = "Reassigned_Donor_Control"
CONTROLS = (NEUTRAL, GEOMETRY_CONTROL, DONOR_CONTROL)
SHARED_FEATURE_FLOW = 'Shared_Feature_Flow'
PREDICTED_EFFECT_FLOW = 'Predicted_Effect_Flow'
PHYSICAL_PROGRESS_FLOW = 'Physical_Progress_Flow'
GEOMETRIC_PROGRESS_FLOW = 'Geometric_Progress_Flow'
REASSIGNED_PROGRESS_FLOW = 'Reassigned_Progress_Flow'
INDIVIDUAL_PROGRESS_FLOW = 'Individual_Progress_Flow'
USEFUL_PAIR_FLOW = 'Useful_Pair_Flow'
GEOMETRY_USEFUL_PAIR_FLOW = 'Geometry_Useful_Pair_Flow'
THRESHOLD_MOTION_FLOW = 'Threshold_Motion_Flow'
FIELD_CHOICE_FLOW = 'Field_Choice_Flow'
GEOMETRY_FIELD_CHOICE_FLOW = 'Geometry_Field_Choice_Flow'
CHOICE_CONFIGURATIONS = (THRESHOLD_MOTION_FLOW, FIELD_CHOICE_FLOW, GEOMETRY_FIELD_CHOICE_FLOW)
GROUPED_CONFIGURATIONS = (INDIVIDUAL_PROGRESS_FLOW, USEFUL_PAIR_FLOW, GEOMETRY_USEFUL_PAIR_FLOW,
                          *CHOICE_CONFIGURATIONS)
SAME_SUPPORT_GEOMETRIC_RESPONSE = 'Same_Support_Geometric_Receiver_Response'
PHYSICAL_CONFIGURATIONS = (SHARED_FEATURE_FLOW, PREDICTED_EFFECT_FLOW, PHYSICAL_PROGRESS_FLOW,
                           GEOMETRIC_PROGRESS_FLOW, REASSIGNED_PROGRESS_FLOW, *GROUPED_CONFIGURATIONS)
CONFIGURATIONS = LEGACY + TEACHING + (SIGNED,) + CONTROLS + PHYSICAL_CONFIGURATIONS
QUESTION_VISIT_BRIDGE_TIME = "question_visit"


def public_treatment(configuration):
    """Supervision labels affect neither the condition packet nor the decoder."""
    if configuration in (GEOMETRY_USEFUL_PAIR_FLOW, GEOMETRY_FIELD_CHOICE_FLOW):
        return SAME_SUPPORT_GEOMETRIC_RESPONSE
    if configuration in GROUPED_CONFIGURATIONS:
        return ORGANIZED
    if configuration in LEGACY:
        return configuration
    if configuration in TEACHING or configuration in (NEUTRAL, SIGNED, SHARED_FEATURE_FLOW,
                                                       PREDICTED_EFFECT_FLOW, PHYSICAL_PROGRESS_FLOW):
        return ORGANIZED
    if configuration in (GEOMETRY_CONTROL, GEOMETRIC_PROGRESS_FLOW):
        return GEOMETRY
    if configuration in (DONOR_CONTROL, REASSIGNED_PROGRESS_FLOW):
        return REASSIGNED
    raise ValueError(f"Unknown field edit configuration {configuration!r}")


@dataclass(frozen=True, slots=True)
class FieldRecipe:
    focus: str | None = None
    velocity: bool = False
    neutral: bool = False
    bridge_time_schedule: str | None = None


def field_recipe(configuration, teaching=None, *, bridge_time_schedule=None):
    """Controls must explicitly identify the matched teaching law on disk."""
    if configuration in PHYSICAL_CONFIGURATIONS:
        if teaching not in (None, VELOCITY) or bridge_time_schedule not in (None, QUESTION_VISIT_BRIDGE_TIME):
            raise ValueError('Physical response flow reuses the paired velocity and question-visit schedule')
        teaching, bridge_time_schedule = VELOCITY, QUESTION_VISIT_BRIDGE_TIME
    elif configuration in CONTROLS or configuration == SIGNED:
        if teaching not in TEACHING:
            raise ValueError("Specify the selected teaching configuration")
    elif teaching is not None:
        raise ValueError("Unexpected teaching override on a standalone recipe")
    elif configuration in TEACHING:
        teaching = configuration
    elif configuration not in LEGACY:
        raise ValueError(f"Unknown field edit configuration {configuration!r}")
    velocity = teaching == VELOCITY
    if bridge_time_schedule not in (None, QUESTION_VISIT_BRIDGE_TIME):
        raise ValueError(f"Unknown paired velocity bridge time schedule {bridge_time_schedule!r}")
    if bridge_time_schedule is not None and not velocity:
        raise ValueError("A bridge time schedule requires paired velocity supervision")
    if teaching is None:
        return FieldRecipe()
    return FieldRecipe("historical" if teaching == FOCUSED else "reversal", velocity=velocity,
                       neutral=configuration == NEUTRAL, bridge_time_schedule=bridge_time_schedule)

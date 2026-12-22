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
CONFIGURATIONS = LEGACY + TEACHING + (SIGNED,) + CONTROLS


def public_treatment(configuration):
    """Supervision labels affect neither the condition packet nor the decoder."""
    if configuration in LEGACY:
        return configuration
    if configuration in TEACHING or configuration in (NEUTRAL, SIGNED):
        return ORGANIZED
    if configuration == GEOMETRY_CONTROL:
        return GEOMETRY
    if configuration == DONOR_CONTROL:
        return REASSIGNED
    raise ValueError(f"Unknown field edit configuration {configuration!r}")


@dataclass(frozen=True, slots=True)
class FieldRecipe:
    focus: str | None = None
    velocity: bool = False
    neutral: bool = False


def field_recipe(configuration, teaching=None):
    """Controls must explicitly identify the matched teaching law on disk."""
    if configuration in CONTROLS or configuration == SIGNED:
        if teaching not in TEACHING:
            raise ValueError("Specify the selected teaching configuration")
    elif teaching is not None:
        raise ValueError("Unexpected teaching override on a standalone recipe")
    elif configuration in LEGACY:
        return FieldRecipe()
    elif configuration in TEACHING:
        teaching = configuration
    else:
        raise ValueError(f"Unknown field edit configuration {configuration!r}")
    return FieldRecipe("historical" if teaching == FOCUSED else "reversal",
                       velocity=teaching == VELOCITY, neutral=configuration == NEUTRAL)

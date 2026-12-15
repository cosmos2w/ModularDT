"""Restore self-contained joint predictors without training providers or labels."""
from __future__ import annotations

from collections.abc import Mapping

from .parameter_averaging import load_inference_weights


def restore_relation_anchored_predictor(saved, *, device='cpu', weights='raw'):
    """Return a native adapter ready to predict a newly prescribed input.

    The checkpoint owns model construction and TRAIN-fitted transforms.
    Dataset readers, response decks, calibration files and optimizer/provider
    state have no role in this prediction-only operation.
    """
    identity = saved.get('experiment_identity', {})
    provider = identity.get('provider_identity', {})
    adapter = provider.get('adapter_state')
    if not isinstance(adapter, Mapping):
        raise ValueError('A self-contained predictor requires its saved native adapter state.')
    schema = adapter.get('schema')
    if schema == 'wind_relation_anchored_adapter_v1':
        from windfarm.relation_anchored import WindRelationAnchoredAdapter
        model = WindRelationAnchoredAdapter.from_state_payload(adapter, device=device)
    elif schema == 'thermal_interaction_reused_detail_anchored_member_routing_adapter_v1':
        from channelthermal.member_routing import ThermalDetailAnchoredMemberRoutingAdapter
        model = ThermalDetailAnchoredMemberRoutingAdapter.from_state_payload(adapter, device=device)
    else:
        raise ValueError(f'Unsupported self-contained relation-anchored adapter schema: {schema!r}.')
    if model.state_payload() != dict(adapter):
        raise ValueError('The restored predictor differs from its saved native constructor or transforms.')
    expected = provider.get('model_config')
    if expected is not None and model.core.get_config() != expected:
        raise ValueError('The saved model configuration differs from its native adapter metadata.')
    load_inference_weights(model, saved, weights=weights)
    return model.to(device).eval()

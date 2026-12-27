from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.field_effect_batch import stack_effect_sites
from honf_inverse_core.assembly.field_effects import FiniteEffectDecoder, FiniteEffectEncoder
from honf_inverse_core.assembly.field_encoding import (
    ALIGNED_RESPONSE, FieldObservation, FieldPaths, FieldPreference, FieldRequest, FieldScene,
    prepare_field_scene, prepare_response_scene,
)
from honf_inverse_core.assembly.field_finite_condition import FiniteProbeReader
from honf_inverse_core.assembly.field_finite_motion import RealizedMotions, finite_motions
from honf_inverse_core.assembly.field_finite_score import packet_sites, score_request
from honf_inverse_core.assembly.field_fit import PHYSICAL_CHECKPOINT_SCHEMA, restore_model
from honf_inverse_core.assembly.field_flow import field_model_dimensions, integrate_field_flow, stack_field_conditions
from honf_inverse_core.assembly.field_flow_batch import PHYSICAL_RESPONSE
from honf_inverse_core.assembly.field_physical_flow import PhysicalFieldFlow
from honf_inverse_core.assembly.field_physical_progress import paired_progress_loss
from honf_inverse_core.assembly.field_recipes import PHYSICAL_PROGRESS_FLOW
from honf_inverse_core.assembly.joint_coordinates import tangent
from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows


class FixtureMotion:
    def __init__(self, source, cap=.05):
        self.source = source
        self.cap = cap

    def realize(self, motion):
        projector = motion.new_tensor(self.source.projector)
        actual = (motion.flatten(1) @ projector.T).reshape_as(motion).clamp(-self.cap, self.cap)
        return RealizedMotions(actual, actual.detach().numpy(), np.ones(len(actual), dtype=bool))

    @staticmethod
    def site_support(realized, sites):
        return np.ones((len(realized.actions), len(sites)), dtype=bool)


@pytest.fixture
def physical_scene():
    observation = FieldObservation(np.array([[2., 4.], [4., 2.], [1., 1.]]), np.ones((3, 2), bool),
                                   np.array([[.1], [.5], [.9]]), np.array([1., 2., 1.]))
    free = np.array([[True, False], [True, True]])
    scales = np.ones((2, 2))
    projector = tangent(free, scales, np.array([[[1., 0.], [1., 0.]]]))
    paths = np.array([(site, receiver, donor) for site in range(3) for receiver in range(2) for donor in range(4)])
    native = FieldPaths(paths, np.full(len(paths), .125), np.ones((2, 2, 1)))
    raw = FieldScene(observation, np.ones((2, 2)), np.array([[.15], [.85]]), free, scales, projector,
                     np.array([[.3], [.7]]), native, field_scale=[2., 4.], member_ids=('left', 'right'))
    physical = replace(raw, free=np.ones_like(free), projector=np.eye(4))
    source = prepare_field_scene(raw)
    source.attach_response(prepare_response_scene(physical))
    return source


def request():
    row = SpatialRow((SpatialTerm(0, (0, 1), 1., reference=2.),), 'product', 2., 4., None)
    preference = FieldPreference((1, 2), 1, [1., -2.], [1., 1.], scale=2., projection='full')
    return FieldRequest(compile_rows([row]), (preference,))


def test_finite_request_uses_exact_product_and_matches_cross_gradient(physical_scene):
    packet = physical_scene.pack(request())
    sites = packet_sites(packet)
    changes = torch.tensor([[[.5, .5], [0., .25], [0., -.5]], [[0., 0.], [0., 0.], [0., 0.]]])
    support = np.ones((2, 3), dtype=bool)
    scored = score_request(packet, sites, changes, support)
    # The expanded row's canonical sign is negative because the first atom
    # subtracts twice the first factor: -(3 * (6 - 2) - 2 * (4 - 2)) / 2.
    torch.testing.assert_close(scored.rows[:, 0, 0], torch.tensor([-4., 0.]))
    torch.testing.assert_close(scored.rows[:, 1, 7], torch.tensor([0., 2. ** -.5]))
    assert scored.available.tolist() == [True, True]
    support[1, 0] = False
    assert score_request(packet, sites, changes, support).available.tolist() == [True, False]
    cross_scores = torch.tensor([[-.2, -1.], [-.6, -.4]], requires_grad=True)
    paired_progress_loss(cross_scores).backward()
    assert (cross_scores.grad.diagonal() < 0.).all()
    assert not cross_scores.grad.flip(1).diagonal().any()


def test_progress_clips_aggregates_and_hard_deficit_includes_guards(physical_scene):
    guards = [SpatialRow((SpatialTerm(site, (0,), 1.),), 'factor', 1., -1., 1., role='guard') for site in (0, 1)]
    packet = physical_scene.pack(FieldRequest(compile_rows(guards)))
    changes = torch.tensor([[[2., 0.], [0., 0.]]])
    outcome = score_request(packet, packet_sites(packet), changes, np.ones((1, 2), dtype=bool))
    # The hard deficit is 3, clipped to 2. Guard damage averages 3 and 0.
    torch.testing.assert_close(outcome.utility, torch.tensor([-3.5]))


def test_probe_cache_budget_and_stage_work_are_separate_from_finite_values(tmp_path, physical_scene):
    source = physical_scene
    motion_map = FixtureMotion(source)
    packet = replace(source.pack(request()), motion_map=motion_map)
    effect_sites = stack_effect_sites([source], [np.arange(3)], physical=True)
    encoder = FiniteEffectEncoder.from_sites(effect_sites, width=8).eval()
    decoder = FiniteEffectDecoder(8, 2).eval()
    motions = finite_motions(source, motion_map)
    site_ids = packet_sites(packet)
    options = dict(owners=2, rows=len(packet.rows), device='cpu')
    reader = FiniteProbeReader(site_chunk=2, action_chunk=2)
    large = FiniteProbeReader(cache_bytes=36 * 1024**3)
    assert large.field_capacity + large.score_capacity == large.cache_bytes
    assert large.score_limit > reader.score_limit
    assert large.score_capacity > reader.score_capacity
    path = tmp_path / 'finite_probe_work.jsonl'
    with reader.record_work(path, epoch=2, partition='training', stage='ordinary_supervision'):
        cold = reader.read(encoder, decoder, [packet], **options)
        assert reader.last_work['finite_probe_block_misses'] == 2
        assert reader.last_work['finite_probe_sites_computed'] == 3
        warm = reader.read(encoder, decoder, [packet], **options)
        assert reader.last_work['finite_probe_score_hits'] == 1
        assert reader.last_work['finite_probe_decoder_calls'] == 0
        reader.set_stage('paired_replay')
        new_request = replace(packet, request=replace(packet.request))
        same_fields = reader.read(encoder, decoder, [new_request], **options)
        assert reader.last_work['finite_probe_block_hits'] == 2
        reader.predict(encoder, decoder, source, site_ids, motions.realized.actions[:2])
    stages = [json.loads(line) for line in path.read_text().splitlines()]
    assert [item['stage'] for item in stages] == ['ordinary_supervision', 'paired_replay']
    ordinary, replay = stages
    assert ordinary['encode_calls'] == 2 and ordinary['finite_probe_score_hits'] == 1
    assert ordinary['finite_probe_sites_requested'] == 6 and ordinary['finite_probe_sites_computed'] == 3
    assert ordinary['finite_probe_action_site_pairs'] == 3 * len(motions.realized.actions)
    assert replay['progress_response_sites'] == 3 and replay['progress_response_action_site_pairs'] == 6
    assert replay['progress_response_decoder_calls'] == 2

    reader.clear_cache()
    assert not any(reader.cache_occupancy().values())
    next_search = reader.read(encoder, decoder, [packet], **options)
    assert reader.last_work['finite_probe_parent_misses'] == 1
    assert reader.last_work['finite_probe_sites_computed'] == 3

    many_sites = 2 * len(motions.realized.actions) * len(site_ids) * 2 * 4
    capacity = (motions.buffer_bytes + many_sites) * 8 // 7 + 2
    small = FiniteProbeReader(site_chunk=2, action_chunk=2, cache_bytes=capacity)
    small.read(encoder, decoder, [packet], **options)
    other_packet = replace(packet, motion_map=FixtureMotion(source))
    small.read(encoder, decoder, [other_packet], **options)
    assert small.last_work['finite_probe_parent_evictions'] == 1
    recomputed = small.read(encoder, decoder, [packet], **options)
    assert small.last_work['finite_probe_parent_misses'] == 1
    assert sum(small.cache_occupancy()[key] for key in ('field_cache_bytes', 'score_cache_bytes')) <= capacity

    disabled = FiniteProbeReader(site_chunk=2, action_chunk=2, cache_bytes=0)
    uncached = disabled.read(encoder, decoder, [packet], **options)
    assert disabled.cache_occupancy() == dict(field_cache_bytes=0, score_cache_bytes=0,
                                               resident_parent_charts=0, resident_request_scores=0)
    for values in (warm, same_fields, next_search, recomputed, uncached):
        for actual, expected in zip(values, cold, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)


def test_probe_chunks_permissions_and_embedded_response_reload(tmp_path, physical_scene):
    source = physical_scene
    motion_map = FixtureMotion(source)
    initial = request()
    opposite = replace(initial, preferences=(replace(initial.preferences[0], desired=[-1., 2.]),))
    packets = [replace(source.pack(item), motion_map=motion_map) for item in (initial, opposite)]
    batch = stack_field_conditions(packets, response=PHYSICAL_RESPONSE)
    dims = field_model_dimensions(batch, width=16, response_width=8)
    sites = stack_effect_sites([source], [np.arange(3)], physical=True)
    dims['finite_response'] = dict(
        relation_treatment=ALIGNED_RESPONSE, dimensions=dict(
            member_dim=sites.members.shape[-1], context_dim=sites.context.shape[-1], query_dim=sites.position.shape[-1],
            axes=2, fields=2, contrast_dim=1, receiver_value_dim=0, width=8,
        ),
    )
    dims['finite_compatibility'] = True
    torch.manual_seed(45)
    model = PhysicalFieldFlow(**dims).eval()
    probes = finite_motions(source, motion_map)
    assert len(probes.index) == 4 * np.count_nonzero(source.free) + 8
    assert np.all(probes.realized.actions[:, 0, 1].numpy() == 0.)
    assert probes.repeated.any()
    actions = probes.realized.actions.to(torch.float32)
    actions.requires_grad_()
    all_sites = np.arange(3)
    whole = model.probe_reader.predict(model.response, model.frozen_decoder, source, all_sites, actions)
    chunked = FiniteProbeReader(site_chunk=1, action_chunk=2).predict(model.response, model.frozen_decoder,
                                                                   source, all_sites, actions)
    torch.testing.assert_close(whole, chunked)
    whole.square().sum().backward()
    assert actions.grad.norm() > 0.
    assert all(parameter.grad is None for parameter in model.frozen_decoder.parameters())
    assert all(parameter.grad is None for parameter in model.response.parameters())

    noise = torch.randn(1, 2, 2, 2).expand(2, -1, -1, -1)
    with torch.no_grad():
        assert not model.response_motion.finite.weight.any()
        model.response_motion.finite.weight.fill_(.1)
        motions = integrate_field_flow(model, batch, noise)
        assert model.probe_reader.last_work['finite_probe_sites_computed'] == 3
        zeroed = integrate_field_flow(model, dict(batch, finite_intervention='zero_compatibility'), noise)
        assert model.probe_reader.last_work['finite_probe_sites_computed'] == 0
        assert (motions - zeroed).abs().max() > 1.e-6
        permuted = integrate_field_flow(model, dict(batch, finite_intervention='permuted_signed_effects'), noise)
        assert (motions - permuted).abs().max() > 1.e-6
        masked = PhysicalFieldFlow(**dict(dims, finite_compatibility=False)).eval()
        masked.load_state_dict(model.state_dict())
        torch.testing.assert_close(zeroed, integrate_field_flow(masked, batch, noise), rtol=0., atol=0.)
        assert masked.probe_reader.last_work['finite_probe_sites_computed'] == 3
        state = dict(schema=PHYSICAL_CHECKPOINT_SCHEMA, configuration=PHYSICAL_PROGRESS_FLOW,
                     model=model.state_dict(), dimensions=dims, normalization={}, seed=0, epoch=1)
        checkpoint = tmp_path / 'physical.pt'
        torch.save(state, checkpoint)
        restored, *_ = restore_model(checkpoint, 'cpu')
        torch.testing.assert_close(motions, integrate_field_flow(restored, batch, noise), rtol=0., atol=0.)
        narrower = FixtureMotion(source, cap=.01)
        changed = stack_field_conditions([replace(packet, motion_map=narrower) for packet in packets],
                                         response=PHYSICAL_RESPONSE)
        narrowed_motions = integrate_field_flow(restored, changed, noise)
        assert restored.probe_reader.last_work['finite_probe_sites_computed'] == 3
        assert (motions - narrowed_motions).abs().max() > 1.e-6
    state['model'] = {key: value for key, value in state['model'].items() if not key.startswith('frozen_decoder.')}
    torch.save(state, checkpoint)
    with pytest.raises(ValueError, match='missing frozen response decoder'):
        restore_model(checkpoint, 'cpu')


def test_mandatory_preference_drops_partial_support_only_when_requested(physical_scene):
    from honf_inverse_core.assembly.field_multi_request import read_request, write_request
    from honf_inverse_core.assembly.field_pair_progress import partial_preferences

    optional = request()
    mandatory = replace(optional, preferences=(replace(optional.preferences[0], mandatory=True),))
    assert 'mandatory' not in write_request(optional)['preferences'][0]
    assert read_request(write_request(mandatory)).preferences[0].mandatory
    live = np.array([[True, True, False], [True, True, True], [False, True, True]])
    for target in (optional, mandatory):
        packet = physical_scene.pack(target)
        sites = packet_sites(packet)
        score = score_request(packet, sites, torch.zeros((3, 3, 2)), live)
        assert score.available.tolist() == [target is optional, True, False]
        assert partial_preferences(packet, sites, live).tolist() == [target is mandatory, False, False]


def test_direct_ranking_uses_sampler_probes_and_respects_missing_support(physical_scene):
    motion_map = FixtureMotion(physical_scene)
    packet = replace(physical_scene.pack(request()), motion_map=motion_map)
    sites = stack_effect_sites([physical_scene], [np.arange(3)], physical=True)
    encoder = FiniteEffectEncoder.from_sites(sites, width=8).eval()
    decoder = FiniteEffectDecoder(8, 2).eval()
    with torch.no_grad():
        for parameter in decoder.parameters():
            parameter.zero_()
    options = dict(owners=2, rows=len(packet.rows), device='cpu')
    for compact in (True, False):
        reader = FiniteProbeReader(site_chunk=2, compact=compact, retain_catalogue=True)
        reader.read(encoder, decoder, [packet], **options)
        probes, order, utility = reader.rank_probes(encoder, decoder, packet)
        np.testing.assert_array_equal(probes.physical, reader.last_catalogue[0])
        assert len(np.unique(probes.physical, axis=0)) == len(order) > 1
        np.testing.assert_array_equal(order, np.arange(len(order)))
        np.testing.assert_array_equal(utility, np.repeat(utility[0], len(order)))
        assert reader.last_work['finite_probe_decoder_calls'] == 0
        missing = FixtureMotion(physical_scene)
        missing.site_support = lambda actions, sites: np.zeros((len(actions.actions), len(sites)), bool)
        _, order, _ = reader.rank_probes(encoder, decoder, replace(packet, motion_map=missing))
        assert not len(order)


def test_choice_slots_preserve_realized_identity_and_mask_duplicates(physical_scene):
    packet = replace(physical_scene.pack(request()), motion_map=FixtureMotion(physical_scene))
    sites = stack_effect_sites([physical_scene], [np.arange(3)], physical=True)
    encoder = FiniteEffectEncoder.from_sites(sites, width=8).eval()
    decoder = FiniteEffectDecoder(8, 2).eval()
    reader = FiniteProbeReader(compact=True)
    table = reader.candidate_table(encoder, decoder, packet)
    _, _, _, actions, valid = reader.read(encoder, decoder, [packet], owners=2, rows=len(packet.rows),
                                         device='cpu', include_actions=True)
    assert valid.sum().item() == len(table.order)
    assert table.motions.repeated.any()
    assert not valid[0, table.motions.repeated].any()
    torch.testing.assert_close(actions[0, valid[0]], table.motions.realized.actions.float())
    assert reader.last_work['finite_probe_action_site_pairs'] == 0

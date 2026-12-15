"""3D Wind evidence keeps directed identities and discloses slice omissions."""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from honf_viz.organization_data import apply_figure_scope, load_scene
from windfarm.organization_capture import make_plotter_slice
from tools import wind_organization_capture as capture_tool


def fixture():
    module_ids = np.array([11, 77])
    environment_ids = np.array([100, 101, 102, 103])
    environment_xyz = np.array([[0., 0., 1.], [1., 0., 1.], [0., 0., 3.], [1., 0., 3.]])
    module_xyz = np.array([[.2, .1, 1.2], [.8, .1, 2.5]])
    def batch(value, dtype=None):
        return torch.as_tensor(np.asarray(value)[None], dtype=dtype)
    scene = SimpleNamespace(module_coordinates=batch(module_xyz), module_ids=batch(module_ids),
        module_mask=batch([True, True]), module_measure=batch([1., 1.]), module_features=batch([[.5, .8], [.5, .8]]),
        module_characteristic_lengths=batch([[1., 1., 1.], [1., 1., 1.]]),
        environment_coordinates=batch(environment_xyz), environment_ids=batch(environment_ids),
        environment_mask=batch([True] * 4), environment_measure=batch([2.] * 4),
        environment_features=batch(np.ones((4, 7))),
        environment_characteristic_lengths=batch(np.tile([1., 2., 2.], (4, 1))),
        operating_features=batch(np.zeros(11)), coordinate_origin=batch([-.5, -1., 0.]),
        coordinate_scale=batch([2., 2., 4.]))
    matrix = np.array([[.2, .1, .4, 0., .3, 0.], [.1, .4, 0., .2, 0., .3],
                       [.3, 0., .1, 0., .5, .1], [0., .3, 0., .2, 0., .5]])
    def packed(values):
        slots, weights, offsets = [], [], [0]
        for row in values:
            used = np.flatnonzero(row)
            slots.extend(used)
            weights.extend(row[used])
            offsets.append(len(slots))
        slots = np.asarray(slots, dtype=np.int64)
        ids = np.r_[module_ids, environment_ids][slots]
        return {'offsets': batch(offsets, torch.long), 'member_index': torch.as_tensor(slots),
                'original_id': torch.as_tensor(ids), 'is_module': torch.as_tensor(slots < 2),
                'access_weight': torch.as_tensor(weights, dtype=torch.float64)}
    access = {'own_e_member_index': batch(np.arange(4), torch.long),
              'full': packed(matrix), 'restricted': packed(matrix * .5), 'provenance': {}}
    stages = []
    for route, receivers, donors in (('mm', module_ids, module_ids), ('em', environment_ids, module_ids),
                                      ('ee', environment_ids, environment_ids), ('me', module_ids, environment_ids)):
        gate = np.arange(1, 1 + len(receivers) * len(donors)).reshape(len(receivers), len(donors)) / 100.
        stages.append({'stage': 'cycle1/' + route, 'route': route,
            'receiver_role': route[0].upper(), 'donor_role': route[1].upper(),
            'source_state_version': 'actual-source', 'application': 'actual-application',
            'receiver_ids': batch(receivers), 'donor_ids': batch(donors),
            'gate': batch(gate), 'allowed': batch(np.ones_like(gate, dtype=bool)),
            'coefficients': None, 'message_mass': None})
    return scene, {'prepared_e_access': access, 'contextual_stages': stages}, matrix


def test_slice_preserves_original_members_and_reports_omissions(tmp_path):
    scene, relationships, original = fixture()
    arrays, metadata = make_plotter_slice(scene, relationships, z_layer=0)
    np.testing.assert_array_equal(arrays['module_ids'], [11, 77])
    np.testing.assert_array_equal(arrays['environment_ids'], [100, 101])
    np.testing.assert_array_equal(arrays['C_full'], original[np.ix_([0, 1], [0, 1, 2, 3])])
    np.testing.assert_allclose(arrays['omitted_environment_access_mass_full'], [.3, .3])
    np.testing.assert_allclose(arrays['C_restricted'], arrays['C_full'] * .5)
    assert metadata['environment_layer_z_bounds_D'] == [0., 2.]
    assert metadata['directory_omissions']['full']['omitted_environment_ids'] == [102, 103]
    np.testing.assert_allclose(metadata['directory_omissions']['full']['full_mass_by_address'], [1.0, 1.0])
    assert metadata['directory_omissions']['full']['retained_mass_fraction'] == pytest.approx(.7)
    assert metadata['full_3d_capture_required'] is True
    for stage in metadata['context_stages']:
        assert stage['direction'] == 'receiver <- donor'
        assert stage['source_state_version'] == 'actual-source'
    ee = next(stage for stage in relationships['contextual_stages'] if stage['route'] == 'ee')
    np.testing.assert_array_equal(arrays['context_cycle1_ee'], ee['gate'][0].numpy()[:2, :2])
    me = next(stage for stage in metadata['context_stages'] if stage['stage'] == 'cycle1/me')
    np.testing.assert_allclose(me['omitted_donor_gate_sum_by_displayed_receiver'], [.07, .15])
    output = tmp_path / 'scene.npz'
    np.savez_compressed(output, **arrays)
    output.with_suffix('.json').write_text(json.dumps(metadata))
    plotted = load_scene('Wind slice', output)
    assert plotted.m_ids == ('M11', 'M77') and plotted.e_ids == ('E100', 'E101')
    np.testing.assert_array_equal(plotted.C, arrays['C_restricted'])
    assert set(plotted.gates) == {'mm', 'em', 'ee', 'me'}


def test_missing_route_is_never_synthesized_and_bad_identity_fails():
    scene, relationships, _ = fixture()
    relationships['contextual_stages'] = [stage for stage in relationships['contextual_stages'] if stage['route'] != 'me']
    arrays, _ = make_plotter_slice(scene, relationships, z_layer=1)
    assert 'context_cycle1_me' not in arrays
    assert 'context_cycle1_em' in arrays
    relationships['contextual_stages'][0]['donor_ids'][0, 0] = -5
    with pytest.raises(ValueError, match='IDs'):
        make_plotter_slice(scene, relationships, z_layer=0)
    with pytest.raises(ValueError, match='z_layer'):
        make_plotter_slice(scene, relationships, z_layer=9)


def test_capture_wires_selected_weights_and_target_free_scene(tmp_path, monkeypatch):
    scene, relationships, _ = fixture()
    observations = {}
    class Case:
        case, index, layout_index, wind_direction_deg, diameter_m = 'wind-fixture', 7, 3, 270., 100.
        @property
        def run(self):
            raise AssertionError('A saved physical target must not be read.')
        def geometry_for_queries(self, coordinates):
            observations['geometry_query'] = np.asarray(coordinates).copy()
    case = Case()
    provider = SimpleNamespace(view=SimpleNamespace(run=lambda row: case))
    class Core:
        query_tile_size = 64
        def prepare(self, received, *, trace_request):
            assert received is scene and trace_request == {'actual': True}
            observations['prepared'] = True
            return SimpleNamespace(work_counts={'scene_preparations': 1})
        def decode(self, prepared, query, *, intervention, return_trace):
            assert intervention == {'read_mode': 'full'} and return_trace
            return SimpleNamespace(work_counts={'query_rows': len(query.coordinates[0])}, trace={
                'member_weights_M': torch.tensor([[[.1, .2]]]),
                'member_weights_E': torch.tensor([[[.1, .2, .3, .4]]]),
                'original_module_ids': scene.module_ids, 'original_environment_ids': scene.environment_ids})
    class Model:
        core = Core()
        def eval(self):
            observations['eval'] = True
        def parameters(self):
            return iter([torch.nn.Parameter(torch.zeros(1))])
        def make_scene(self, received):
            assert received is case
            return scene
        def make_query(self, received, coordinates):
            assert received is scene
            return SimpleNamespace(coordinates=coordinates[None], query_ids=torch.tensor([[9]]))
    def restore(recipe, run, checkpoint, device, *, weights):
        observations['selected_weights'] = weights
        return Model(), provider, {'epoch': 1500}, '/data2/fixture-checkpoint.pt'
    monkeypatch.setattr(capture_tool, 'restore_model', restore)
    monkeypatch.setattr(capture_tool, 'admitted_rows', lambda provider, recipe, split, rows: rows)
    monkeypatch.setattr(capture_tool, 'capture_applied_relationships', lambda core, prepared: relationships)
    monkeypatch.setattr(capture_tool, 'contextual_coefficients_trace_request', lambda core: {'actual': True})
    monkeypatch.setattr(capture_tool, '_capture_root', lambda: tmp_path)
    with pytest.raises(ValueError, match='storage root'):
        capture_tool._output_paths(tmp_path.parent / 'outside.json')
    output = tmp_path / 'capture.json'
    result = capture_tool.capture({'dataset': 'wind'}, 'fixture-run', 'latest', device='cpu',
        weights='averaged', split='validation', row=7, queries=[[.5, .25, 1.]], z_layer=0, output=output)
    assert observations['selected_weights'] == 'averaged' and observations['eval'] and observations['prepared']
    assert result['physical_targets_used_in_scene_or_query'] is False
    assert result['read_mode'] == 'full' and result['row'] == 7
    with np.load(output.with_suffix('.npz'), allow_pickle=False) as saved:
        key = result['capture']['final_query_trace']['member_weights_E']['array_key']
        np.testing.assert_allclose(saved[key], [[[.1, .2, .3, .4]]])
        geometry_key = result['capture']['geometry']['module_characteristic_lengths']['array_key']
        np.testing.assert_array_equal(saved[geometry_key], [[[1., 1., 1.], [1., 1., 1.]]])
    slice_json = output.with_name('capture_xy_slice.json')
    assert json.loads(slice_json.read_text())['full_3d_capture_required'] is True
    with pytest.raises(FileExistsError):
        capture_tool.capture({'dataset': 'wind'}, 'fixture-run', 'latest', device='cpu',
            weights='raw', split='validation', row=7, queries=[[.5, .25, 1.]], z_layer=0, output=output)


def test_slice_figure_titles_captions_and_per_address_evidence(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from honf_viz.organization_overview import render_incidence, render_overview
    from honf_viz.organization_services import render_donor_services, render_incoming_neighborhoods
    from honf_viz.organization_connected_hyperedges import render_connectivity_hyperedges

    original_scene, relationships, _ = fixture()
    arrays, metadata = make_plotter_slice(original_scene, relationships, z_layer=0)
    metadata.update(case='fixture', partition='validation', epoch=1500, checkpoint='fixture',
                    coordinate_units='rotor diameters', inference_weights='averaged')
    source = tmp_path / 'slice.npz'
    np.savez_compressed(source, **arrays)
    source.with_suffix('.json').write_text(json.dumps(metadata))
    scene = load_scene('Averaged fixture', source)
    # Inspect the actual figure title at save time, along with the gallery
    # caption and numerical evidence returned by each renderer.
    titles = []
    save = Figure.savefig
    def checked_save(fig, *args, **kwargs):
        titles.append(fig._suptitle.get_text())
        return save(fig, *args, **kwargs)
    monkeypatch.setattr(Figure, 'savefig', checked_save)
    artifacts = [render_overview([scene], tmp_path), render_incidence([scene], tmp_path)]
    artifacts.extend(render_donor_services([scene], tmp_path, per_role=1))
    artifacts.append(render_incoming_neighborhoods([scene], tmp_path, per_role=1))
    artifacts.extend(render_connectivity_hyperedges([scene], tmp_path, edges=1))
    assert titles and all('Wind XY layer z=1 D' in title for title in titles)
    assert len({artifact.title for artifact in artifacts}) == len(artifacts)
    for artifact in artifacts:
        assert 'Wind XY layer z=1 D' in artifact.title
        assert 'only E addresses and E donors at this height' in artifact.caption
        assert 'without renormalizing' in artifact.caption
        scope = artifact.evidence['display_scope']['Averaged fixture']
        assert scope['displayed_address_ids'] == ['E100', 'E101']
        np.testing.assert_allclose(scope['omitted_mass_by_address'], [.15, .15])
        assert scope['inference_weights'] == 'averaged'
    assert scene.identity()['inference_weights'] == 'averaged'
    # Existing 2D figures retain their previous text and evidence semantics.
    legacy = replace(scene, metadata={})
    sentinel = SimpleNamespace(_suptitle=None)
    evidence = {}
    assert apply_figure_scope(sentinel, '01_test', 'Whole-layout access regions', 'Original caption',
                              evidence, [legacy]) == ('Whole-layout access regions', 'Original caption')
    assert evidence == {}


def test_plotter_gallery_uses_saved_wind_scope(tmp_path, monkeypatch):
    import sys
    from honf_viz import organization_overview, organization_services, organization_connected_hyperedges
    from honf_viz.organization_data import FigureArtifact
    from tools import plot_honf_organization

    scene, relationships, _ = fixture()
    arrays, metadata = make_plotter_slice(scene, relationships, z_layer=0)
    metadata.update(case='fixture', partition='validation', epoch=1500,
                    inference_weights='averaged', capture_source='full_capture.json')
    source = tmp_path / 'slice.npz'
    np.savez_compressed(source, **arrays)
    source.with_suffix('.json').write_text(json.dumps(metadata))
    artifact = FigureArtifact('fixture', 'Fixture', 'Fixture caption', {})
    monkeypatch.setattr(organization_overview, 'render_overview', lambda *args: artifact)
    monkeypatch.setattr(organization_overview, 'render_incidence', lambda *args: artifact)
    monkeypatch.setattr(organization_services, 'render_donor_services', lambda *args, **kwargs: [])
    monkeypatch.setattr(organization_services, 'render_incoming_neighborhoods', lambda *args, **kwargs: artifact)
    monkeypatch.setattr(organization_connected_hyperedges, 'render_connectivity_hyperedges', lambda *args, **kwargs: [])
    output = tmp_path / 'gallery'
    monkeypatch.setattr(sys, 'argv', ['plot_honf_organization.py', '--scene', f'Averaged fixture={source}',
                                      '--output', str(output)])
    assert plot_honf_organization.main() == 0
    gallery = (output / 'README.md').read_text()
    assert '# Wind XY organization layer z=1 D' in gallery
    assert 'only the selected E members' in gallery and 'without renormalization' in gallery
    evidence = json.loads((output / 'evidence.json').read_text())
    scope = evidence['scenes'][0]['display_scope']
    assert scope['inference_weights'] == 'averaged'
    assert scope['full_3d_capture'] == 'full_capture.json'
    np.testing.assert_allclose(scope['omitted_mass_by_address'], [.15, .15])

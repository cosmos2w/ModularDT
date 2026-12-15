"""Each process segment retains its own command, output, cost and exit."""
import copy
import json
from pathlib import Path
import subprocess
import sys

from tools.launch_training_segment import fit_command, prepare_segment


def runtime(tmp_path):
    trainer = tmp_path / 'trainer.py'
    trainer.write_text("print('recorded process output')\nraise SystemExit(7)\n")
    return {'python': sys.executable, 'trainer': str(trainer), 'recipe_path': 'saved.json',
        'run_output': str(tmp_path / 'Run_Name'), 'resume': True, 'stop_after_epoch': 3000,
        'segment_root': str(tmp_path / 'segments'), 'working_directory': str(tmp_path)}


def test_segments_preserve_independent_logs_time_exit_and_source(tmp_path):
    settings = runtime(tmp_path)
    first, first_receipt = prepare_segment(settings, device='cpu', stop_after=2100)
    second, second_receipt = prepare_segment(settings, device='cpu', stop_after=2500)
    assert first.parent != second.parent
    for script, receipt in ((first, first_receipt), (second, second_receipt)):
        result = subprocess.run([str(script)], check=False)
        assert result.returncode == 7
        assert json.loads(Path(receipt['exit_record']).read_text()) == {'exit_code': 7}
        assert Path(receipt['process_log']).read_text() == 'recorded process output\n'
        assert (script.parent / 'trainer_source.py').read_text() == Path(settings['trainer']).read_text()
        assert 'Elapsed (wall clock)' in Path(receipt['process_time']).read_text()
        assert 'source_state' in json.loads((script.parent / 'launch_receipt.json').read_text())
    assert first.read_text() != second.read_text()


def test_runtime_device_and_stop_leave_input_configuration_untouched(tmp_path):
    settings = runtime(tmp_path)
    original = copy.deepcopy(settings)
    command = fit_command(settings, device='cuda:2', stop_after=2100)
    assert command[command.index('--device') + 1] == 'cuda:2'
    assert command[command.index('--stop-after') + 1] == '2100'
    assert command[-2:] == ['--resume', 'latest']
    assert '--extend-horizon' not in command and settings == original


def test_fresh_runtime_uses_its_first_real_checkpoint_on_resume(tmp_path):
    settings = runtime(tmp_path)
    settings['resume'] = 'auto'
    assert '--resume' not in fit_command(settings, device='cpu', stop_after=100)
    path = Path(settings['run_output']) / 'checkpoints/latest_model.pt'
    path.parent.mkdir(parents=True)
    path.touch()
    assert fit_command(settings, device='cpu', stop_after=500)[-2:] == ['--resume', 'latest']

#!/usr/bin/env python3
"""Launch an independently recorded training segment from runtime settings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

try:
    from .relation_anchored_train import PROJECT
except ImportError:
    from relation_anchored_train import PROJECT

from honf_runtime.reproducibility import source_state_snapshot
from honf_runtime.unified_training import _atomic_json


def fit_command(runtime, *, device=None, stop_after=None):
    selected = device or runtime.get('device')
    if not selected:
        raise ValueError('Select the permitted device in runtime configuration or --device.')
    stop = stop_after if stop_after is not None else runtime['stop_after_epoch']
    trainer = runtime.get('trainer', str(PROJECT / 'tools/relation_anchored_train.py'))
    command = [runtime.get('python', sys.executable), '-u', trainer,
        'fit', '--recipe', str(runtime['recipe_path']), '--output', str(runtime['run_output']),
        '--stop-after', str(stop), '--device', selected]
    resume = runtime.get('resume')
    if resume == 'auto':
        resume = (Path(runtime['run_output']) / 'checkpoints/latest_model.pt').is_file()
    if resume:
        command.extend(('--resume', 'latest'))
    return command


def prepare_segment(runtime, *, device=None, stop_after=None):
    """Create unique process artifacts; keep earlier launches untouched."""
    fit = fit_command(runtime, device=device, stop_after=stop_after)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    stop = stop_after if stop_after is not None else runtime['stop_after_epoch']
    segment = Path(runtime['segment_root']).expanduser().resolve() / f'{stamp}_through_epoch_{stop}'
    segment.mkdir(parents=True, exist_ok=False)
    log, timing = segment / 'process.log', segment / 'process_time.txt'
    threads = str(runtime.get('threads', 1))
    command = ['env', '-u', 'HONF_QUALIFICATION_DETERMINISTIC', '-u', 'CUBLAS_WORKSPACE_CONFIG',
        'OMP_NUM_THREADS=' + threads, 'MKL_NUM_THREADS=' + threads,
        'PYTHONPATH=' + runtime.get('pythonpath', 'src:tools'),
        '/usr/bin/time', '-v', '-o', str(timing), *fit]
    script = segment / 'launch.sh'
    script.write_text('#!/usr/bin/env bash\nset -uo pipefail\n'
        + f"ulimit -n {int(runtime.get('open_file_limit', 8192))}\n"
        + 'cd ' + shlex.quote(str(runtime.get('working_directory', PROJECT)))
        + '\n' + shlex.join(command) + ' > ' + shlex.quote(str(log)) + ' 2>&1\n'
        + 'training_exit=$?\n'
        + 'printf \'{"exit_code": %d}\\n\' "$training_exit" > '
        + shlex.quote(str(segment / 'exit.json')) + '\nexit "$training_exit"\n')
    script.chmod(0o750)
    receipt = {'segment': str(segment), 'command': command,
        'process_log': str(log), 'process_time': str(timing), 'exit_record': str(segment / 'exit.json'),
        'review_epochs': runtime.get('review_epochs', []), 'started_unix': time.time(),
        'source_state': source_state_snapshot(runtime.get('working_directory', PROJECT))}
    _atomic_json(segment / 'runtime.json', {**runtime, 'device': device or runtime.get('device'),
                                           'stop_after_epoch': stop})
    _atomic_json(segment / 'launch_receipt.json', receipt)
    changes = subprocess.run(['git', '-C', str(runtime.get('working_directory', PROJECT)),
        'diff', 'HEAD'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False)
    if changes.returncode == 0:
        (segment / 'source_changes.diff').write_text(changes.stdout)
    trainer = Path(runtime.get('trainer', str(PROJECT / 'tools/relation_anchored_train.py')))
    if not trainer.is_absolute():
        trainer = Path(runtime.get('working_directory', PROJECT)) / trainer
    if trainer.is_file():
        shutil.copyfile(trainer, segment / 'trainer_source.py')
    return script, receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--device')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--print-command', action='store_true')
    args = parser.parse_args(argv)
    runtime = json.loads(args.runtime.read_text())
    command = fit_command(runtime, device=args.device, stop_after=args.stop_after)
    if args.print_command:
        print(shlex.join(command))
        return 0
    script, receipt = prepare_segment(runtime, device=args.device, stop_after=args.stop_after)
    session = runtime['tmux_session'] + '_' + script.parent.name.split('_through_epoch_', 1)[0].replace('.', '_')
    subprocess.run(['tmux', 'new-session', '-d', '-s', session, str(script)], check=True)
    receipt.update(tmux_session=session, pane_pid=int(subprocess.check_output(
        ['tmux', 'display-message', '-p', '-t', session, '#{pane_pid}'], text=True)))
    _atomic_json(script.parent / 'launch_receipt.json', receipt)
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

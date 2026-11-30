"""Send the frozen ranking study to a Colab CPU session and download its output."""
import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from colab_cli.client import Accelerator
from run_qwen_alpha_quick import DOWNLOADS, run


RUN_ID = 'rankic-colab-ranking-study'
SCALE_RUN_ID = 'rankic-colab-ranking-scale-study'
PARENT = 'rankic-colab-residual-study-results.zip'


def payload(root, *, scale=False):
    sys.path.insert(0, str(root / 'qwen-alpha-starter'))
    from build_colab import source_archive

    run_id = SCALE_RUN_ID if scale else RUN_ID
    parent_name = f'{RUN_ID}-results.zip' if scale else PARENT
    expected_runs = 2 if scale else 18
    module = 'ranking_scale' if scale else 'ranking_study'
    code = source_archive()
    with ZipFile(root / DOWNLOADS / parent_name) as previous:
        report = json.loads(previous.read('validation/report.json'))
        if (report['status'] != 'complete' or report['expected_runs'] != report['completed_runs']
                or len(report['completed_runs']) != expected_runs):
            raise ValueError(f'Expected {expected_runs} completed validation runs in {parent_name}')
        experiment = previous.read('validation/experiment.json')
        manifest = previous.read('validation/data_manifest.json')
    return f'''from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from shutil import make_archive
import subprocess
import sys
import traceback
from zipfile import ZipFile

root = Path('/content/Qwen-Alpha/{run_id}')
root.mkdir(parents=True, exist_ok=True)
project = Path('/content/qwen-ranking-src')
project.mkdir(parents=True, exist_ok=True)
os.environ.update(OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')


def python(*args):
    command = [sys.executable, '-u', *map(str, args)]
    with subprocess.Popen(command, cwd=project, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding='utf-8', errors='replace') as process:
        for line in process.stdout:
            print(line.rstrip(), flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


try:
    archive = b64decode({b64encode(code).decode('ascii')!r})
    if sha256(archive).hexdigest() != {sha256(code).hexdigest()!r}:
        raise ValueError('Ranking study source checksum does not match')
    with ZipFile(BytesIO(archive)) as bundle:
        bundle.extractall(project)
    (root / 'source.zip').write_bytes(archive)
    (root / 'parent_experiment.json').write_bytes({experiment!r})
    (root / 'parent_data_manifest.json').write_bytes({manifest!r})
    print('[qwen-ranking] Preparing the pinned project and numerical dependencies', flush=True)
    python('-m', 'pip', 'install', '--quiet', '-e', f'{{project}}[ranking]')
    python('-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_ranking_*.py', '-v')
    python('-m', 'qwen_alpha.{module}', '--parent', root / 'parent_experiment.json',
           '--manifest', root / 'parent_data_manifest.json', '--output', root / 'validation',
           '--cache', '/content/qwen-ranking-cache/coinmetrics')
except BaseException:
    (root / 'remote_failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
    raise
finally:
    make_archive('/content/{run_id}-results', 'zip', root_dir=root)
    print('[qwen-ranking] Archive ready', flush=True)
'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scale', action='store_true', help='Run the earlier-history learning curve')
    args = parser.parse_args()
    project = Path.cwd()
    raise SystemExit(run(project, Accelerator.NONE,
                         run_id=SCALE_RUN_ID if args.scale else RUN_ID,
                         profile='ranking-scale' if args.scale else 'ranking',
                         payload=payload(project, scale=args.scale)))

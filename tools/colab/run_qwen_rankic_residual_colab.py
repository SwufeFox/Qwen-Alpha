"""Launch the nested residual validation through the existing Colab CLI transport."""
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from colab_cli.client import Accelerator
from run_qwen_alpha_quick import DOWNLOADS, run


RUN_ID = 'rankic-colab-residual-study'
PARENT = 'rankic-colab-numeric-study-results.zip'


def payload(root):
    sys.path.insert(0, str(root / 'qwen-alpha-starter'))
    from build_colab import source_archive

    code = source_archive()
    with ZipFile(root / DOWNLOADS / PARENT) as previous:
        prefix = next(name.removesuffix('report.json') for name in previous.namelist()
                      if name.endswith('/validation/report.json'))
        report = json.loads(previous.read(prefix + 'report.json'))
        if report['status'] != 'complete' or len(report['completed_runs']) != 36:
            raise ValueError('The parent study must contain all 36 validation runs')
        experiment = previous.read(prefix + 'experiment.json')
        manifest = previous.read(prefix + 'data_manifest.json')
    digest = sha256(code).hexdigest()
    source = f'''from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import make_archive
import subprocess
import sys
import traceback
from zipfile import ZipFile

root = Path('/content/Qwen-Alpha/{RUN_ID}')
root.mkdir(parents=True, exist_ok=True)
project = Path('/content/qwen-residual-src')
project.mkdir(parents=True, exist_ok=True)


def python(*arguments):
    command = [sys.executable, '-u', *map(str, arguments)]
    with subprocess.Popen(command, cwd=project, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding='utf-8', errors='replace') as process:
        for line in process.stdout:
            print(line.rstrip(), flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


try:
    archive = b64decode({b64encode(code).decode('ascii')!r})
    if sha256(archive).hexdigest() != {digest!r}:
        raise ValueError('Residual study source checksum does not match')
    with ZipFile(BytesIO(archive)) as bundle:
        bundle.extractall(project)
    (root / 'source.zip').write_bytes(archive)
    (root / 'parent_experiment.json').write_bytes({experiment!r})
    (root / 'parent_data_manifest.json').write_bytes({manifest!r})
    print('[qwen-residual] Installing the pinned project on the Colab runtime', flush=True)
    python('-m', 'pip', 'install', '--quiet', '-e', f'{{project}}[train]')
    python('-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_residual_study.py', '-v')
    python('-m', 'qwen_alpha.residual_study', '--parent', root / 'parent_experiment.json',
           '--manifest', root / 'parent_data_manifest.json', '--output', root / 'validation',
           '--cache', '/content/qwen-residual-cache/coinmetrics')
except BaseException:
    (root / 'remote_failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
    raise
finally:
    make_archive('/content/{RUN_ID}-results', 'zip', root_dir=root)
    print('[qwen-residual] Archive ready', flush=True)
'''
    compile(source, '<Colab residual runner>', 'exec')
    return source


if __name__ == '__main__':
    root = Path.cwd()
    raise SystemExit(run(root, Accelerator(sys.argv[1].upper()), run_id=RUN_ID,
                         profile='residual', payload=payload(root)))

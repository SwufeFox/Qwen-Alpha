"""Run the frozen forward ranking study through the existing Colab CLI session."""
from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

from colab_cli.client import Accelerator
from run_qwen_alpha_quick import DOWNLOADS, run


RUN_ID = 'rankic-colab-ranking-forward-study'
OPENED = '[qwen-ranking] Opened forward holdout '


def payload(root, lock_path, extension):
    lock = json.loads(lock_path.read_bytes())
    protocol = lock['locked']
    price_bytes = extension.read_bytes()
    if sha256(price_bytes).hexdigest() != protocol['source']['extension_sha256']:
        raise ValueError('The extension differs from the frozen PriceUSD input')
    sys.path.insert(0, str(root / 'qwen-alpha-starter'))
    from build_colab import source_archive

    package = BytesIO()
    with ZipFile(package, 'w', compression=ZIP_DEFLATED, compresslevel=9) as bundle:
        bundle.writestr('source.zip', source_archive())
        bundle.writestr('holdout_lock.json', lock_path.read_bytes())
        bundle.writestr('extension.csv', price_bytes)
    archive = package.getvalue()
    pins = tuple(f'{name}=={protocol["environment"][name]}' for name in ('numpy', 'scipy'))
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

root = Path('/content/Qwen-Alpha/{RUN_ID}')
root.mkdir(parents=True, exist_ok=True)
project = Path('/content/qwen-ranking-forward-src')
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
    archive = b64decode({b64encode(archive).decode('ascii')!r})
    if sha256(archive).hexdigest() != {sha256(archive).hexdigest()!r}:
        raise ValueError('Forward bundle checksum does not match')
    with ZipFile(BytesIO(archive)) as bundle:
        bundle.extractall(root)
    with ZipFile(root / 'source.zip') as source:
        source.extractall(project)
    print('[qwen-ranking] Preparing the frozen forward environment', flush=True)
    python('-m', 'pip', 'install', '--quiet', '-e', f'{{project}}[ranking]', *{pins!r})
    python('-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_ranking_*.py', '-v')
    python('-m', 'qwen_alpha.ranking_forward', 'run', '--lock', root / 'holdout_lock.json',
           '--extension', root / 'extension.csv', '--output', root / 'validation',
           '--cache', '/content/qwen-ranking-forward-cache')
except BaseException:
    (root / 'remote_failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
    raise
finally:
    make_archive('/content/{RUN_ID}-results', 'zip', root_dir=root)
    print('[qwen-ranking] Archive ready', flush=True)
'''


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--extension', type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    access = root / 'experiments' / 'rankic' / 'forward-confirmation' / 'validation' / 'holdout_access.jsonl'
    downloads = root / DOWNLOADS
    log = downloads / f'{RUN_ID}.log'
    if access.is_file() or (log.is_file() and OPENED in log.read_text(encoding='utf-8')):
        raise SystemExit('The frozen forward holdout was already opened. Use the saved result or partial archive.')
    for artifact in downloads.glob('qwen-alpha-forward-*-partial.zip'):
        with ZipFile(artifact) as bundle:
            if 'validation/holdout_access.jsonl' in bundle.namelist():
                raise SystemExit('The frozen forward holdout was already opened. Use the saved partial archive.')
    return run(root, Accelerator.NONE, run_id=RUN_ID, profile='forward',
               payload=payload(root, args.lock, args.extension))


if __name__ == '__main__':
    raise SystemExit(main())

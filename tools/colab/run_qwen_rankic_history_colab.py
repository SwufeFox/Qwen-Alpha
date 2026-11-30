"""Run only the static and online RankIC medians in an isolated Colab CLI VM."""
from __future__ import annotations

import ast
from base64 import b64decode, b64encode
from contextlib import suppress
import csv
from hashlib import sha256
from io import StringIO, TextIOWrapper
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Timer
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from colab_cli.client import Accelerator, Assignment, Variant
from colab_cli.state import SessionState
from run_qwen_alpha_quick import (
    COLAB, DOWNLOADS, Request, State, WindowsTLS, auth, brief, native_session, release, safe, setup_logging,
)


SOURCE = 'rankic-colab-numeric-study-results.zip'
RESULT = 'rankic-colab-historical-baselines-results.zip'
REMOTE_INPUT = 'content/qwen-historical-input.zip'
RESULT_DIR = '/content/qwen-historical-output'
ANALYSIS = 'evaluate_qwen_rankic_history.py'


def pack_input(root, output):
    notebook = json.loads((root / 'Qwen_Alpha_Colab.ipynb').read_text(encoding='utf-8'))
    setup = ''.join(next(cell['source'] for cell in notebook['cells'] if cell['id'] == 'embedded-source'))
    node = next(node for node in ast.walk(ast.parse(setup)) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == 'b64decode')
    code = b64decode(ast.literal_eval(node.args[0]))
    prediction_buffer = StringIO(newline='')
    study = root / DOWNLOADS / SOURCE
    with ZipFile(study) as original:
        prefix = next(name.removesuffix('predictions.csv') for name in original.namelist()
                      if name.endswith('/validation/predictions.csv'))
        with original.open(prefix + 'predictions.csv') as raw, TextIOWrapper(raw, encoding='utf-8', newline='') as stream:
            rows = csv.DictReader(stream)
            writer = csv.DictWriter(prediction_buffer, fieldnames=rows.fieldnames)
            writer.writeheader()
            for row in rows:
                if row['view'] == 'joint' and row['model'] in {'mean', 'numeric_transformer'}:
                    writer.writerow(row)
        predictions = prediction_buffer.getvalue().encode('utf-8')
        provenance = {'parent_artifact': SOURCE, 'parent_artifact_sha256': sha256(study.read_bytes()).hexdigest(),
                      'selected_predictions_sha256': sha256(predictions).hexdigest()}
        with ZipFile(output, 'w', compression=ZIP_DEFLATED, compresslevel=6) as bundle:
            for name in ('experiment.json', 'data_manifest.json'):
                bundle.writestr(name, original.read(prefix + name))
            bundle.writestr('provenance.json', json.dumps(provenance, indent=2) + '\n')
            bundle.writestr('saved_predictions.csv', predictions)
            bundle.writestr('code.zip', code)
            bundle.writestr(ANALYSIS, Path(__file__).with_name(ANALYSIS).read_bytes())


def remote_script():
    return f'''from io import BytesIO
from pathlib import Path
from shutil import make_archive
import subprocess
import sys
import traceback
from zipfile import ZipFile

source = Path('/{REMOTE_INPUT}')
output = Path('{RESULT_DIR}')
output.mkdir(parents=True, exist_ok=True)
project = Path('/content/qwen-history-project')
project.mkdir(parents=True, exist_ok=True)
try:
    with ZipFile(source) as bundle:
        with ZipFile(BytesIO(bundle.read('code.zip'))) as package:
            package.extractall(project)
        (project / {ANALYSIS!r}).write_bytes(bundle.read({ANALYSIS!r}))
    args = [sys.executable, '-u', str(project / {ANALYSIS!r}), str(source), str(output)]
    with subprocess.Popen(args, cwd=project, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding='utf-8', errors='replace') as process:
        for line in process.stdout:
            print(line.rstrip(), flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, args)
except BaseException:
    (output / 'remote_failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
    raise
finally:
    make_archive('/content/qwen-historical-results', 'zip', root_dir=output)
    print('[qwen-history] Archive ready', flush=True)
'''


def upload(proxy, source):
    url = proxy.url.rstrip('/') + f'/api/contents/{REMOTE_INPUT}'
    content = b64encode(source.read_bytes()).decode('ascii')
    payload = {'type': 'file', 'format': 'base64', 'content': content}
    with native_session() as native:
        response = native.put(url, json=payload, headers={'X-Colab-Runtime-Proxy-Token': proxy.token},
                              allow_redirects=False)
        if response.status_code not in (200, 201):
            raise RuntimeError(f'Colab input upload returned HTTP {response.status_code}.')


def download(proxy, target):
    url = proxy.url.rstrip('/') + '/files/content/qwen-historical-results.zip'
    with native_session() as native:
        response = native.get(url, headers={'X-Colab-Runtime-Proxy-Token': proxy.token}, allow_redirects=False)
        if response.status_code != 200:
            raise RuntimeError(f'Colab output download returned HTTP {response.status_code}.')
        target.write_bytes(response.content)


def run(root):
    downloads = root / DOWNLOADS
    destination = downloads / RESULT
    if destination.exists():
        raise SystemExit('The historical result archive already exists.')
    os.environ.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', COLAB_CLI_ASSIGN_RETRIES='2', COLAB_CLI_RETRY_BACKOFF='8')
    setup_logging(False)
    oauth = Request(session=native_session())
    auth.Request = lambda: oauth
    state = State()
    client = state.client
    client.session._auth_request = oauth
    client.session.mount(COLAB, WindowsTLS())
    if client.list_assignments():
        raise SystemExit('An existing Colab assignment needs identification before this run.')
    request = uuid4()
    session = f'qwen-alpha-history-{request.hex[:8]}'
    endpoint = None
    completed = False
    downloads.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='qwen-rankic-history-') as scratch, (downloads / 'rankic-colab-historical-baselines.log').open('a', encoding='utf-8') as log:
        work = Path(scratch)
        input_zip = work / 'input.zip'
        pack_input(root, input_zip)
        runner = work / 'colab_historical.py'
        source = remote_script()
        compile(source, str(runner), 'exec')
        runner.write_text(source, encoding='utf-8')
        print('[qwen-history] Requesting an isolated Colab CPU session', flush=True)
        try:
            try:
                assignment = client.assign(request, variant=Variant.DEFAULT)
            except Exception as error:
                print(f'[qwen-history] CPU assignment: {brief(error)}', flush=True)
                assignment = client._get_assignment(request, Variant.DEFAULT, None)
                if not isinstance(assignment, Assignment):
                    raise RuntimeError(f'Colab CPU was not allocated: {brief(error)}') from None
            endpoint = assignment.endpoint
            proxy = assignment.runtime_proxy_info
            state.store.add(SessionState(name=session, url=proxy.url, token=proxy.token, endpoint=endpoint,
                                         token_expires_at=proxy.expires_at(), variant=Variant.DEFAULT.value,
                                         accelerator=Accelerator.NONE.value))
            print('[qwen-history] CPU session ready', flush=True)
            upload(proxy, input_zip)
            print('[qwen-history] Verified inputs uploaded', flush=True)
            launcher = Path(__file__).with_name('run_qwen_alpha_quick.py')
            args = [sys.executable, '-u', '-B', str(launcher), '--cli', 'exec', '-s', session, '-f', str(runner), '--timeout', '360']
            with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  encoding='utf-8', errors='replace') as process:
                deadline = Timer(720, process.kill)
                deadline.start()
                try:
                    for line in process.stdout:
                        redacted = safe(line.rstrip())
                        log.write(redacted + '\n')
                        log.flush()
                        if redacted.startswith(('[qwen-history]', 'ValueError:', 'RuntimeError:', 'Traceback')):
                            print(redacted, flush=True)
                    status = process.wait()
                finally:
                    deadline.cancel()
            downloaded = work / RESULT
            download(proxy, downloaded)
            with ZipFile(downloaded) as bundle:
                if broken := bundle.testzip():
                    raise RuntimeError(f'Historical archive CRC failed: {broken}')
                if 'historical_baselines_report.json' in bundle.namelist():
                    result = json.loads(bundle.read('historical_baselines_report.json'))
                    completed = status == 0 and result['status'] == 'complete'
            path = destination if completed else destination.with_name(f'{session}-partial.zip')
            with downloaded.open('rb') as source, path.open('xb') as result:
                shutil.copyfileobj(source, result)
            print(f'[qwen-history] Saved {path.name}', flush=True)
        except Exception as error:
            detail = safe(str(error)) if isinstance(error, RuntimeError) else brief(error)
            log.write(f'Colab CPU: {detail}\n')
            print(f'[qwen-history] Run issue: {detail}', flush=True)
        finally:
            if not endpoint:
                with suppress(Exception):
                    assignment = client._get_assignment(request, Variant.DEFAULT, None)
                    if isinstance(assignment, Assignment):
                        endpoint = assignment.endpoint
            if endpoint:
                print('[qwen-history] Releasing Colab CPU', flush=True)
                active = release(client, endpoint)
                state.store.remove(session)
            else:
                active = client.list_assignments()
            print(f'[qwen-history] Active assignments: {len(active)}', flush=True)
    return int(not completed)


if __name__ == '__main__':
    raise SystemExit(run(Path.cwd()))

"""Run the existing notebook on one Colab GPU and always release the assignment."""
from contextlib import suppress
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Timer
from time import sleep
from uuid import uuid4
from urllib.parse import urlparse
from urllib import request as urllib_request
from zipfile import ZipFile

_proxy_url = urllib_request.getproxies().get('https')
if not _proxy_url and sys.platform == 'win32':
    _proxy_url = urllib_request.getproxies_registry().get('https')
PROXY = urlparse(_proxy_url or '')
SOCKS_PROXY = f'socks5h://{PROXY.hostname}:{PROXY.port}'


import requests
from colab_cli import auth
from colab_cli.client import Accelerator, Assignment, Variant
from colab_cli.common import State, setup_logging
from colab_cli.state import SessionState
from google.auth.transport.requests import Request
from websocket import WebSocketApp


NUMERIC_STUDY = os.environ.get('QWEN_COLAB_PROFILE') == 'numeric-study'
RUN_ID = 'rankic-colab-numeric-study' if NUMERIC_STUDY else 'rankic-colab-quick'
ARCHIVE = f'{RUN_ID}-results.zip'
DOWNLOADS = Path('.colab-downloads')
COLAB = 'https://colab.research.google.com/'


def cli_with_socks():
    if PROXY.hostname not in ('127.0.0.1', 'localhost', '::1') or not PROXY.port:
        raise RuntimeError('The configured local SOCKS-capable proxy is unavailable.')
    os.environ.update(HTTPS_PROXY=SOCKS_PROXY, HTTP_PROXY=SOCKS_PROXY, ALL_PROXY=SOCKS_PROXY,
                      COLAB_CLI_REQUEST_TIMEOUT='35', REQUEST_TIMEOUT='75')
    from colab_cli.cli import main
    from jupyter_kernel_client import manager

    native = native_session()
    auth.Request = lambda: Request(session=native)

    def fetch(url, token=None, **kwargs):
        method = kwargs.pop('method', 'GET')
        headers = {'Accept': 'application/json', 'Content-Type': 'application/json',
                   'User-Agent': 'Jupyter Kernel Client'}
        headers.update(kwargs.pop('headers', {}))
        if token:
            headers['Authorization'] = f'Bearer {token}'
        response = native.request(method, url, headers=headers, allow_redirects=False, **kwargs)
        response.raise_for_status()
        return response

    manager.fetch = fetch
    run_forever = WebSocketApp.run_forever

    def connect(websocket, *args, **kwargs):
        return run_forever(websocket, *args, http_proxy_host=PROXY.hostname, http_proxy_port=PROXY.port,
                           proxy_type='socks5h', http_proxy_timeout=15, **kwargs)

    WebSocketApp.run_forever = connect
    sys.argv = ['colab', *sys.argv[2:]]
    main()


class WindowsTLS(requests.adapters.BaseAdapter):
    """Preserve the CLI request semantics and use the Windows TLS stack."""

    def send(self, request, **kwargs):
        limit = 180 if '/files/content/' in request.url else 75
        if request.method == 'POST' and '/tun/m/assign?' in request.url:
            limit = 165
        headers = {key: value for key, value in request.headers.items() if key.lower() != 'accept-encoding'}
        body_in = request.body
        if request.method == 'POST' and not body_in:
            headers.setdefault('Content-Length', '0')
        fields = [f'url = {json.dumps(request.url)}', f'request = "{request.method}"']
        fields.extend(f'header = {json.dumps(f"{key}: {value}")}' for key, value in headers.items())
        if body_in:
            body_in = body_in.decode('utf-8') if isinstance(body_in, bytes) else body_in
            fields.append(f'data-binary = {json.dumps(body_in, ensure_ascii=False)}')
        use_proxy = os.environ.get('QWEN_COLAB_USE_PROXY') == '1' and PROXY.hostname and PROXY.port
        route = ['--proxy', PROXY.geturl(), '--noproxy', ''] if use_proxy else ['--noproxy', '*']
        result = subprocess.run(
            ['curl.exe', '--config', '-', *route, '--silent', '--show-error',
             '--connect-timeout', '15' if use_proxy else '8', '--max-time', str(limit),
             '--write-out', '\n%{response_code}'],
            input=('\n'.join(fields) + '\n').encode(), capture_output=True, timeout=limit + 6,
        )
        if result.returncode:
            error = requests.ReadTimeout if result.returncode == 28 else requests.ConnectionError
            raise error(f'Windows TLS curl status {result.returncode}', request=request)
        body, status = result.stdout.rsplit(b'\n', 1)
        response = requests.Response()
        response.status_code, response.request, response.url = int(status), request, request.url
        response.encoding, response._content, response._content_consumed = 'utf-8', body, True
        return response

    def close(self):
        pass


def native_session():
    session = requests.Session()
    session.trust_env = False
    session.mount('https://', WindowsTLS())
    return session


def safe(text):
    text = re.sub(r'(https?://[^\s"\'<>?]+)\?[^\s"\'<>]+', r'\1?[redacted]', text)
    return re.sub(r'\b(?:ya29\.|1//)[A-Za-z0-9_.-]+', '[redacted]', text)


def brief(error):
    response = getattr(error, 'response', None)
    status = getattr(response, 'status_code', None)
    if status is None:
        return type(error).__name__
    body = response.text.removeprefix(")]}'\n")
    try:
        message = json.loads(body).get('error', {})
        if isinstance(message, dict):
            reason = message.get('status') or message.get('message')
        else:
            reason = message
    except (ValueError, AttributeError):
        reason = ' '.join(body.strip().split()) if len(body) < 300 and '<' not in body else None
    return f'HTTP {status}' + (f' ({safe(str(reason)[:220])})' if reason else '')


def remote_source(notebook):
    cells = {cell['id']: ''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code'}
    settings = cells['settings'].replace('rankic-study-01', RUN_ID)
    assert settings.count('RUN_QWEN = False') == 1
    phases = ['embedded-source', 'runtime', 'settings', 'controls', 'validation', 'holdout', 'results']
    if NUMERIC_STUDY:
        settings = settings.replace('PROFILE = "quick"', 'PROFILE = "study"')
        settings = settings.replace('RUN_PROPERTY_TESTS = True', 'RUN_PROPERTY_TESTS = False')
        settings = settings.replace('RUN_CONTROLS = True', 'RUN_CONTROLS = False')
        settings = settings.replace('config_text =',
                                    'config["data"]["start"] = "2022-01-01"\n'
                                    'config["training"]["epochs"] = 4\n\nconfig_text =', 1)
        settings += '''\n\ndef python(*args):
    command = [sys.executable, "-u", *map(str, args)]
    with subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace", bufsize=1) as process:
        for line in process.stdout:
            print(line.rstrip(), flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
'''
        cells['baseline-intervals'] = '''import csv

sys.path.insert(0, str(PROJECT))
from qwen_alpha.reporting import evaluate_predictions

with (VALIDATION / "predictions.csv").open(encoding="utf-8", newline="") as handle:
    rows = list(csv.DictReader(handle))
comparisons = (
    ("numeric_vs_train_mean", "mean", "joint", "numeric_transformer", "joint"),
    ("numeric_vs_ridge", "ridge", "joint", "numeric_transformer", "joint"),
    ("numeric_vs_mlp", "numeric_mlp", "joint", "numeric_transformer", "joint"),
    ("explicit_alpha", "numeric_transformer", "market", "numeric_transformer", "joint"),
    ("market_in_addition_to_alpha", "numeric_transformer", "alpha", "numeric_transformer", "joint"),
)

def summarize(predictions):
    report = evaluate_predictions(predictions, comparisons=comparisons, **config["inference"])
    return [item for item in report["comparisons"] if item["scope"] == "seen"]

summary = {"overall": summarize(rows), "by_fold": {}}
for fold in sorted({row["fold"] for row in rows}):
    summary["by_fold"][fold] = summarize(row for row in rows if row["fold"] == fold)
(VALIDATION / "numeric_baseline_comparisons.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
'''
        phases.append('baseline-intervals')
    else:
        settings = settings.replace('RUN_QWEN = False', 'RUN_QWEN = True')
    cells['settings'] = settings
    steps = [(name, cells[name]) for name in phases]
    return f'''from pathlib import Path
from shutil import make_archive
import traceback
RESULTS = Path('/content/Qwen-Alpha/{RUN_ID}')
RESULTS.mkdir(parents=True, exist_ok=True)
try:
    for stage, source in {steps!r}:
        print(f'[qwen-colab] {{stage}}', flush=True)
        exec(compile(source, f'<{{stage}}>', 'exec'), globals())
except BaseException:
    (RESULTS / 'remote_failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
    raise
finally:
    make_archive('/content/{RUN_ID}-results', 'zip', root_dir=RESULTS)
    print('[qwen-colab] Archive ready', flush=True)
'''


def download(cli, name, proxy, target, log, archive_name):
    remote = f'content/{archive_name}'
    command = [*cli, 'download', '-s', name, remote, str(target)]
    with suppress(subprocess.TimeoutExpired):
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, encoding='utf-8', errors='replace', timeout=100)
        log.write(safe(result.stdout + result.stderr))
        if result.returncode == 0:
            return
    url = proxy.url.rstrip('/') + '/files/' + remote
    headers = {'X-Colab-Runtime-Proxy-Token': proxy.token}
    with native_session() as native:
        response = native.get(url, headers=headers, allow_redirects=False)
        if response.status_code != 200:
            raise RuntimeError(f'Results download returned HTTP {response.status_code}.')
        target.write_bytes(response.content)


def release(client, endpoint):
    for attempt in range(4):
        try:
            active = client.list_assignments()
            if any(entry.endpoint == endpoint for entry in active):
                client.unassign(endpoint)
                active = client.list_assignments()
            if all(entry.endpoint != endpoint for entry in active):
                return active
        except Exception:
            if attempt == 3:
                raise
        sleep(2 ** attempt)
    raise RuntimeError('Colab still lists the experiment runtime after shutdown.')


def run(root, accelerator, *, run_id=RUN_ID, profile=None, payload=None):
    cli = [sys.executable, '-u', '-B', __file__, '--cli']
    archive_name = f'{run_id}-results.zip'
    downloads = root / DOWNLOADS
    destination = downloads / archive_name
    if destination.exists():
        raise SystemExit('The results ZIP already exists.')
    if payload is None:
        notebook = json.loads((root / 'Qwen_Alpha_Colab.ipynb').read_text(encoding='utf-8'))
        payload = remote_source(notebook)
    compile(payload, '<remote-runner>', 'exec')
    os.environ.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    os.environ.setdefault('COLAB_CLI_ASSIGN_RETRIES', '0')
    setup_logging(False)
    oauth_transport = Request(session=native_session())
    auth.Request = lambda: oauth_transport
    state = State()
    client = state.client
    client.session._auth_request = oauth_transport
    client.session.mount(COLAB, WindowsTLS())
    if client.list_assignments():
        raise SystemExit('An active assignment needs identification before requesting another runtime.')
    request = uuid4()
    profile = profile or ('numeric' if NUMERIC_STUDY else 'quick')
    name = f'qwen-alpha-{profile}-{request.hex[:8]}'
    variant = Variant.DEFAULT if accelerator is Accelerator.NONE else Variant.GPU
    requested_accelerator = accelerator if variant is Variant.GPU else None
    hardware = accelerator.value if requested_accelerator else 'CPU'
    endpoint = None
    success = False
    allocated = False
    downloads.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='qwen-colab-experiment-') as scratch, (downloads / f'{run_id}.log').open('a', encoding='utf-8') as log:
        directory = Path(scratch)
        runner = directory / 'experiment.py'
        runner.write_text(payload, encoding='utf-8')
        try:
            print(f'[qwen-colab] Requesting {hardware} {name}', flush=True)
            try:
                assignment = client.assign(request, variant=variant, accelerator=requested_accelerator)
            except Exception as error:
                print(f'[qwen-colab] {hardware} allocation: {brief(error)}', flush=True)
                assignment = client._get_assignment(request, variant, requested_accelerator)
                if not isinstance(assignment, Assignment):
                    raise RuntimeError(f'{hardware} allocation did not complete. {brief(error)}') from None
            allocated = True
            endpoint = assignment.endpoint
            proxy = assignment.runtime_proxy_info
            state.store.add(SessionState(name=name, endpoint=endpoint, url=proxy.url, token=proxy.token,
                                         token_expires_at=proxy.expires_at(), variant=variant.value, accelerator=accelerator.value))
            print(f'[qwen-colab] Runtime connected: {hardware} {name}', flush=True)
            command = [*cli, 'exec', '-s', name, '-f', str(runner), '--timeout', '420']
            with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  encoding='utf-8', errors='replace') as job:
                deadline = Timer(1140, job.kill)
                deadline.start()
                try:
                    for line in job.stdout:
                        line = safe(line)
                        log.write(line)
                        log.flush()
                        if line.startswith(('[qwen-colab]', '[qwen-residual]', '[qwen-ranking]', '[colab]', 'NVIDIA ', 'Ran ', 'FAILED')) or 'runs saved' in line or 'Error:' in line:
                            print(line.rstrip(), flush=True)
                    execution_code = job.wait()
                finally:
                    deadline.cancel()
            target = directory / archive_name
            download(cli, name, proxy, target, log, archive_name)
            with ZipFile(target) as bundle:
                if invalid := bundle.testzip():
                    raise RuntimeError(f'Archive CRC failed: {invalid}.')
                for item in bundle.namelist():
                    if item == 'validation/report.json' or item.endswith('/validation/report.json'):
                        report = json.loads(bundle.read(item))
                        extra = any(path.endswith('/numeric_baseline_comparisons.json') for path in bundle.namelist())
                        success = execution_code == 0 and report['status'] == 'complete' and (extra or not NUMERIC_STUDY)
                        print(f"[qwen-colab] RankIC {report['status']}; {len(report['completed_runs'])}/{len(report['expected_runs'])} runs", flush=True)
            saved = destination if success else destination.with_name(f'{name}-partial.zip')
            with target.open('rb') as data, saved.open('xb') as output:
                shutil.copyfileobj(data, output)
            print(f'[qwen-colab] Verified and saved {saved.name}', flush=True)
        except Exception as error:
            detail = safe(str(error)) if isinstance(error, RuntimeError) else brief(error)
            print(f'[qwen-colab] Run issue: {detail}', flush=True)
            log.write(f'{accelerator.value}: {detail}\n')
        finally:
            if not endpoint:
                with suppress(Exception):
                    assignment = client._get_assignment(request, variant, requested_accelerator)
                    if isinstance(assignment, Assignment):
                        endpoint = assignment.endpoint
            if endpoint:
                print(f'[qwen-colab] Releasing {name}', flush=True)
                active = release(client, endpoint)
                state.store.remove(name)
            else:
                active = client.list_assignments()
            print(f'[qwen-colab] Active assignments: {len(active)}', flush=True)
            if any(assignment.endpoint == endpoint for assignment in active):
                raise SystemExit('The experiment runtime is still active.')
    return 0 if success else 1 if allocated else 69


if __name__ == '__main__':
    if sys.argv[1] == '--cli':
        cli_with_socks()
        raise SystemExit(0)
    raise SystemExit(run(Path.cwd(), Accelerator(sys.argv[1].upper())))

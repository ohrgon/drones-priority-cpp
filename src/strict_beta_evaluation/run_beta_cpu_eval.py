"""Isolated, sequential CPU evaluation; never launches or resumes training."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zipfile

sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parent
VERSION = 'strict_beta_cpu_seed42_raw40m_v1'
OUT_NAME = 'exp_BETA_CPU_40M_seed42_v1'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), 'Refuse symlink output: ' + str(path))
    temp = path.with_name(path.name + '.writing.' + str(os.getpid()))
    require(not temp.is_symlink(), 'Refuse symlink temporary output.')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def child_of(root, relative):
    p = Path(relative)
    require(not p.is_absolute(), 'Expected a registered relative path.')
    resolved = (Path(root) / p).resolve()
    require(resolved.is_relative_to(Path(root).resolve()), 'Path escaped its input root.')
    return resolved


def verify_package():
    record = read(PACKAGE / 'PACKAGE_SHA256.json')
    files = record['files']
    require(isinstance(files, dict) and files, 'Empty package hash registration.')
    for name, expected in files.items():
        path = child_of(PACKAGE, name)
        require(path.is_file() and sha(path) == expected, 'Package file changed or missing: ' + name)
    code_files = {str(p.relative_to(PACKAGE)) for p in PACKAGE.rglob('*')
                  if p.is_file() and p.suffix in ('.py', '.json')
                  and '__pycache__' not in p.parts and p.name != 'PACKAGE_SHA256.json'}
    require(code_files <= set(files), 'Unregistered Python/JSON added to this package.')
    return sha(PACKAGE / 'PACKAGE_SHA256.json')


def worker_env(thread_count):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               PYTHONUNBUFFERED='1', OMP_NUM_THREADS=str(thread_count),
               MKL_NUM_THREADS=str(thread_count), OPENBLAS_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1')
    return env


def make_plan(args):
    package_sha = verify_package()
    ref = read(PACKAGE / 'model_reference.json')
    suite = Path(args.suite_root).resolve()
    require(suite.is_dir(), 'Suite root does not exist: ' + str(suite))
    data_root = Path(args.data_root).resolve() if args.data_root else suite.parent
    require(data_root.is_dir(), 'Data root does not exist.')
    out = suite / (OUT_NAME + ('_validation' if args.validation else ''))
    require(not out.is_symlink(), 'Output root cannot be a symlink.')
    models = {m['id']: m for m in ref['models']}
    require(set(models) == {'strict_b0', 'strict_b05', 'strict_b1'}, 'Wrong reference model set.')
    mf = child_of(PACKAGE, ref['manifest']['bundled_path'])
    require(sha(mf) == ref['manifest']['bundled_sha256'], 'Bundled evaluation manifest changed.')
    jobs = []
    for model_id in ('strict_b05', 'strict_b0', 'strict_b1'):
        model = models[model_id]
        cp = child_of(suite, model['checkpoint_relative_path'])
        require(cp.is_file(), 'Registered 40M checkpoint missing: ' + str(cp))
        require(sha(cp) == model['checkpoint_sha256'], '40M checkpoint hash mismatch: ' + model_id)
        threads = model['training_settings'].get('torch_threads')
        require(isinstance(threads, int) and threads > 0, 'Original torch_threads is not registered.')
        splits = ['test'] if model_id == 'strict_b05' else (['test', 'validation'] if args.validation else ['test'])
        for split in splits:
            gate = model_id == 'strict_b05'
            key = 'reference_gate' if gate else model_id + '_' + split
            directory = out / ('reference_gate' if gate else model_id) / split
            jobs.append(dict(key=key, gate=gate, split=split, threads=threads,
                map_ids=list(ref['smoke_reference']['map_ids']) if gate else None,
                evaluator_job=dict(model=model, reference=ref,
                    checkpoint_path=str(cp), manifest_path=str(mf),
                    data_root=str(data_root), runtime_dir=str(PACKAGE / 'runtime' / 'strict'),
                    output_dir=str(directory))))
    plan = dict(version=VERSION, suite_root=str(suite), data_root=str(data_root),
                output_root=str(out), package_root=str(PACKAGE), package_sha256=package_sha,
                reference_sha256=sha(PACKAGE / 'model_reference.json'),
                device='cpu', gpu_processes=0, evaluation_workers=1,
                training_or_optimizer_steps_requested=0, jobs=jobs)
    return plan


def expected_smoke_rows(ref):
    smoke = ref['smoke_reference']
    if 'expected_rows' in smoke:
        return smoke['expected_rows']
    p = child_of(PACKAGE, smoke['bundled_path'])
    require(sha(p) == smoke['sha256'], 'Reference smoke table changed.')
    if p.suffix == '.json':
        data = read(p)
        return data['rows'] if isinstance(data, dict) else data
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check_reference_gate(job):
    directory = Path(job['evaluator_job']['output_dir'])
    expected = expected_smoke_rows(job['evaluator_job']['reference'])
    path = directory / 'raw_per_map.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        observed = list(csv.DictReader(f))
    left = {r['map_id']: r for r in expected}
    right = {r['map_id']: r for r in observed}
    require(len(observed) == len(right) == len(left) == 8 and set(left) == set(right),
            'Reference gate did not reproduce exactly the fixed eight maps.')
    numeric = ('start_r', 'start_c', 'start_heading', 'steps', 'turn_count', 'mission_time_sec',
               'priority_weighted_first_visit_latency_sec', 'coverage_pct',
               'covered_priority_ratio', 'invalid_action_count')
    max_errors = {}
    for map_id, a in left.items():
        b = right[map_id]
        for field in ('map_sha256', 'initial_pair_id', 'checkpoint_sha256', 'source', 'split'):
            require(str(a[field]) == str(b[field]), 'Reference identity differs: ' + field + '/' + map_id)
        def truth(x):
            return str(x).lower() in ('1', 'true', '1.0')
        require(truth(a['is_success']) == truth(b['is_success']), 'Reference coverage success differs.')
        for field in numeric:
            av, bv = float(a[field]), float(b[field])
            require(math.isfinite(av) and math.isfinite(bv) and
                    math.isclose(av, bv, rel_tol=1e-10, abs_tol=2e-6),
                    'Reference metric differs: ' + field + '/' + map_id)
            max_errors[field] = max(max_errors.get(field, 0.), abs(av - bv))
    result = dict(state='passed', checked_at=now(), maps=8, absolute_tolerance=2e-6,
                  relative_tolerance=1e-10, max_absolute_errors=max_errors,
                  checkpoint_sha256=job['evaluator_job']['model']['checkpoint_sha256'],
                  raw_per_map_sha256=sha(path),
                  scope='Fixed baseline replay only; not a beta endpoint result or model selection.')
    write(directory.parent / 'gate_result.json', result)
    return result


def make_upload(root):
    root = Path(root)
    target = root / 'NEXT_UPLOAD.zip'
    temp = root / ('NEXT_UPLOAD.writing.' + str(os.getpid()) + '.zip')
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p.is_symlink() or '.writing.' in p.name:
                continue
            rel = p.relative_to(root)
            if p.suffix not in ('.json', '.csv', '.log') or any(x in rel.parts for x in ('maps', '__pycache__')):
                continue
            z.write(p, str(rel))
        for name in ('model_reference.json', 'PACKAGE_SHA256.json', 'README_KO.md'):
            z.write(PACKAGE / name, 'package_reference/' + name)
    os.replace(temp, target)
    return str(target)


def run_worker(plan, index):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    verify_package()
    require(sha(PACKAGE / 'PACKAGE_SHA256.json') == plan['package_sha256'],
            'Worker package differs from the launch plan.')
    from beta_evaluation import evaluate_job
    job = plan['jobs'][index]
    if not job['gate']:
        gate = plan['jobs'][0]
        require(gate['gate'] and gate['evaluator_job']['model']['id'] == 'strict_b05',
                'The first job must be the fixed beta0.5 reference check.')
        gate_dir = Path(gate['evaluator_job']['output_dir'])
        record = read(gate_dir.parent / 'gate_result.json')
        require(record.get('state') == 'passed' and record.get('maps') == 8 and
                record.get('checkpoint_sha256') == gate['evaluator_job']['model']['checkpoint_sha256'] and
                record.get('raw_per_map_sha256') == sha(gate_dir / 'raw_per_map.csv'),
                'Endpoint evaluation requires the unchanged passed beta0.5 reference check.')
    result = evaluate_job(job['evaluator_job'], split=job['split'], map_ids=job['map_ids'])
    if job['gate']:
        check_reference_gate(job)
    write(Path(plan['output_root']) / 'worker_results' / (job['key'] + '.json'),
          dict(state='completed', job=job['key'], finished_at=now(), result=result))


def supervise(plan):
    out = Path(plan['output_root'])
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.run.lock').open('a+') as guard:
        try:
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('A beta CPU evaluation already owns this output directory.')
        plan_path = out / 'evaluation_plan.json'
        if plan_path.exists():
            require(read(plan_path) == plan, 'Output belongs to a different frozen evaluation plan.')
        else:
            write(plan_path, plan)
        try:
            os.nice(10)
        except OSError:
            pass
        status = dict(state='running', started_at=now(), supervisor_pid=os.getpid(),
                      completed_jobs=[], active_job=None, gpu_processes=0)
        write(out / 'status.json', status)
        try:
            for index, job in enumerate(plan['jobs']):
                verify_package()
                status.update(active_job=job['key'], updated_at=now())
                write(out / 'status.json', status)
                print('[START]', job['key'], 'CPU / threads=' + str(job['threads']), flush=True)
                cmd = [sys.executable, str(PACKAGE / 'run_beta_cpu_eval.py'),
                       '--worker', str(index), '--plan', str(plan_path)]
                child = subprocess.run(cmd, cwd=str(PACKAGE), env=worker_env(job['threads']),
                                       stdin=subprocess.DEVNULL, check=False)
                require(child.returncode == 0,
                        'Evaluation failed; remaining jobs were not started: ' + job['key'])
                status['completed_jobs'].append(job['key'])
                write(out / 'status.json', status)
                archive = make_upload(out)
                print('[DONE]', job['key'], '| upload:', archive, flush=True)
            status.update(state='completed', active_job=None, finished_at=now())
            write(out / 'status.json', status)
            print('[ALL DONE]', make_upload(out), flush=True)
        except BaseException as exc:
            status.update(state='failed', finished_at=now(), error_type=type(exc).__name__, error=str(exc))
            write(out / 'status.json', status)
            make_upload(out)
            print('[STOP]', str(exc), flush=True)
            raise


def process_matches(pid, out):
    try:
        cmd = Path('/proc') / str(int(pid)) / 'cmdline'
        data = cmd.read_bytes().decode(errors='replace').replace('\0', ' ')
        return 'run_beta_cpu_eval.py' in data and '--supervise' in data and str(out) in data
    except (OSError, ValueError):
        return False


def launch(plan, foreground):
    out = Path(plan['output_root'])
    out.mkdir(parents=True, exist_ok=True)
    require(not out.is_symlink(), 'Output root cannot be a symlink.')
    with (out / '.launch.lock').open('a+') as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        pidfile = out / 'launch.json'
        if pidfile.exists():
            old = read(pidfile)
            if process_matches(old['pid'], out):
                print('Already running; PID:', old['pid'])
                print('Console:', old['console'])
                return
        plan_path = out / 'evaluation_plan.json'
        if plan_path.exists():
            require(read(plan_path) == plan, 'Use the existing plan unchanged; this output has a different identity.')
        else:
            write(plan_path, plan)
        if foreground:
            supervise(plan)
            return
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        console = out / ('console_' + stamp + '_' + str(os.getpid()) + '.log')
        require(not console.is_symlink(), 'Refuse symlink console.')
        with console.open('ab', buffering=0) as log:
            p = subprocess.Popen([sys.executable, str(PACKAGE / 'run_beta_cpu_eval.py'),
                                  '--supervise', '--plan', str(plan_path)],
                                 cwd=str(PACKAGE), env=worker_env(plan['jobs'][0]['threads']),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True)
        write(pidfile, dict(pid=p.pid, console=str(console), started_at=now(),
                            plan_sha256=digest(plan), device='cpu'))
        print('Started beta CPU evaluator PID:', p.pid)
        print('GPU use: none. Existing GPU 2/3 training is not modified.')
        print('Console:', console)
        print('Inspect progress: tail -n 80 -f ' + str(console))
        print('After the reference check or each endpoint finishes, upload:', out / 'NEXT_UPLOAD.zip')
        print('If [STOP] appears, preserve the output and upload NEXT_UPLOAD.zip.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite-root', default=str(PACKAGE.parent))
    p.add_argument('--data-root')
    p.add_argument('--validation', action='store_true', help='Also evaluate fixed Validation180 after Test for each endpoint.')
    p.add_argument('--foreground', action='store_true')
    p.add_argument('--plan')
    p.add_argument('--supervise', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--worker', type=int, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if args.worker is not None:
        require(args.plan is not None, 'Worker needs an evaluation plan.')
        run_worker(read(args.plan), args.worker)
    elif args.supervise:
        require(args.plan is not None, 'Supervisor needs an evaluation plan.')
        supervise(read(args.plan))
    else:
        launch(make_plan(args), args.foreground)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('[STOP]', type(exc).__name__ + ':', str(exc), file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(1)

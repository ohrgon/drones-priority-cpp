#!/usr/bin/env python3
"""Independent Table19 training/evaluation queue. Never stops existing workers."""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from table19_common import *
import table19_gates as G

SCRIPT = PACKAGE / 'run_table19_gpu23.py'
MATRIX = [(case, seed) for case in ('NTERM', 'NCOV') for seed in (8, 77)]
EXPECTED_COUNTS = {('synthetic', 'train'):900, ('synthetic', 'validation'):180,
                   ('synthetic', 'test'):720, ('osm', 'test'):500}


def locate_manifest(root):
    candidates = [Path(root) / p for p in (
        'chapter4_COST11_B6_NTERM_NCOV_own5M_to40M_CP5M_VAL1M_seed42/NTERM/manifest.csv',
        'chapter4_relaxedB6_C3NT_COST_SWEEP_seed42/cost11/manifest.csv',
        'chapter4_C3NT_COST11_STRICT_BETA_0_05_1_seed42/beta0p5/manifest.csv')]
    for path in candidates:
        if path.is_file() and not path.is_symlink() and sha(path) == MANIFEST_SHA:
            rr = rows(path)
            require(Counter((r['source'], r['split']) for r in rr) == EXPECTED_COUNTS,
                    'Original Train900/Validation180/Test1220 split changed.')
            for column in ('map_id', 'sha256', 'path'):
                require(len({r[column] for r in rr}) == 2300, 'Duplicate manifest identity: ' + column)
            require(all(Path(r['path']).is_absolute() and Path(r['path']).is_file() for r in rr),
                    'Original map paths are missing; never synthesize substitutes.')
            return path
    raise RuntimeError('The original hash-verified manifest is unavailable.')


def verify_plan(plan):
    verify_package()
    require(plan['version'] == VERSION and plan['package_hashes'] == package_files(), 'Frozen code/plan changed.')
    root, out = Path(plan['suite_root']), Path(plan['output_root'])
    require(out == root / OUT and out.parent == root, 'Unexpected output root.')
    require([(j['case'], j['seed']) for j in plan['jobs']] == MATRIX, 'Four-job matrix changed.')
    require(sha(root / B_OUT / 'plan.json') == plan['b_plan_sha256'], 'Existing B plan changed.')
    from table19_training import validate_job_configuration
    for j in plan['jobs']:
        validate_job_configuration(j)
        require(j['physical_gpu'] == (2 if j['seed'] == 8 else 3)
                and j['gpu_uuid'] == plan['gpu_uuids'][str(j['physical_gpu'])], 'Assigned GPU changed.')
        folder = owned(j['job_dir'], out)
        require(folder == out / j['job_id'] and Path(j['snapshot']) == folder / 'source_snapshot',
                'Job path changed.')
        require(sha(j['manifest']) == MANIFEST_SHA, 'Frozen manifest changed.')
        for name, expected in j['runtime_hashes'].items():
            require(sha(owned(Path(j['snapshot']) / name, out)) == expected, 'Frozen native runtime changed.')


def prepare(root):
    verify_package()
    from table19_training import build_job_template
    root = Path(root).resolve()
    require(root.is_dir(), 'Suite root does not exist.')
    out = owned(root / OUT, root / OUT)
    out.mkdir(exist_ok=True)
    if (out / 'plan.json').is_file():
        plan = read(out / 'plan.json')
        verify_plan(plan)
        return plan
    allowed = {'.launch.lock', '.run.lock', 'initializing.json'} | {f'{c}_seed{s}' for c, s in MATRIX}
    require(all(x.name in allowed for x in out.iterdir()), 'Unrecognized existing output; no overwrite.')
    b_plan_path = root / B_OUT / 'plan.json'
    b_plan = read(b_plan_path)
    require({j['job_id'] for j in b_plan['jobs']} == G.EXPECTED_B, 'Existing B queue is not the expected matrix.')
    inventory = G.gpu_inventory()
    for gpu in (2, 3):
        require({j['gpu_uuid'] for j in b_plan['jobs'] if j['physical_gpu'] == gpu} == {inventory[gpu]},
                'GPU mapping differs from the running B queue.')
    source = locate_manifest(root)
    request = dict(version=VERSION, suite_root=str(root), output_root=str(out),
                   b_plan_sha256=sha(b_plan_path), manifest_sha256=MANIFEST_SHA,
                   gpu_uuids={str(k):v for k,v in inventory.items()}, package_hashes=package_files())
    freeze(out / 'initializing.json', request)
    jobs = []
    for case, seed in MATRIX:
        j = build_job_template(case, seed)
        gpu = 2 if seed == 8 else 3
        folder = out / j['job_id']
        folder.mkdir(exist_ok=True)
        snapshot = folder / 'source_snapshot'
        snapshot.mkdir(exist_ok=True)
        for name, expected in j['runtime_hashes'].items():
            path = owned(snapshot / name, out)
            if not path.exists():
                shutil.copy2(PACKAGE / 'runtime' / case / name, path)
            require(sha(path) == expected, 'Copied native source differs.')
        manifest = folder / 'manifest.csv'
        if not manifest.exists():
            shutil.copy2(source, manifest)
        require(sha(manifest) == MANIFEST_SHA, 'Copied manifest differs.')
        j.update(job_dir=str(folder), snapshot=str(snapshot), manifest=str(manifest),
                 physical_gpu=gpu, gpu_uuid=inventory[gpu], suite_root=str(root),
                 evaluation=dict(seed=42, initial_seed=20260907, cpu_threads=4,
                                 deterministic=True, stage='Raw', n_maps=1220))
        freeze(folder / 'job_definition.json', j)
        j['job_definition_sha256'] = sha(folder / 'job_definition.json')
        jobs.append(j)
    plan = dict(**request, jobs=jobs, protocol=dict(cases=['NTERM','NCOV'], B=6,
        stage_targets=[5000000,20000000,40000000], actual_stage_steps=[5005312,20004864,40001536],
        ppo_epoch_counters=[2444,9768,19532], source_seed42_weights_used=False,
        fresh_first5M=True, constant_lr_after5M=5e-5, intermediate_validation=False,
        final_checkpoint_only=True, cpu_eval_stage='Raw', physical_gpus=[2,3],
        maximum_training_workers=2, maximum_per_gpu=1, maximum_evaluators=1,
        training_failure='pause all new training and evaluation; preserve running workers',
        evaluation_failure='pause new evaluation only; keep the GPU training queue advancing',
        cpu_dependency_failure='wait evaluation only; record the observation without a worker failure',
        cpu_coordination='selector completion, active B CPU observation, shared lock per map; no JLS or B evaluation completion gate'))
    freeze(out / 'plan.json', plan)
    verify_plan(plan)
    return plan


def worker_env(job, phase):
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = job['gpu_uuid'] if phase == 'train' else ''
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONUNBUFFERED'] = '1'
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '4' if phase in ('train', 'test') else '1'
    return env


def receipt(job, phase):
    folder = Path(job['job_dir'])
    name = {'check':'preflight.json', 'train':'training_result.json', 'test':'evaluation_test_result.json'}[phase]
    if not (folder / name).is_file():
        return False
    r = read(folder / name)
    if phase == 'check':
        require(r.get('state') == 'verified' and r.get('case') == job['case']
                and r.get('seed') == job['seed'] and r.get('verified_training_arrays') == 900
                and r.get('optimizer_updates') == 0 and r.get('cpu_only_preflight') is True,
                'Invalid Train900 preflight receipt.')
    elif phase == 'train':
        require(r.get('state') == 'completed' and r.get('job_id') == job['job_id']
                and r.get('case') == job['case'] and r.get('seed') == job['seed']
                and r.get('actual_timesteps') == 40_001_536
                and r.get('status', {}).get('ppo_epoch_counter') == 19532,
                'Invalid final40M training receipt.')
        require(Path(job['job_dir']).resolve() in Path(r['final_model']).resolve().parents
                and Path(r['final_model']).is_file(), 'Missing final model.')
    else:
        train = read(folder / 'training_result.json')
        require(r.get('state') == 'completed' and r.get('job_id') == job['job_id']
                and r.get('n_maps') == 1220 and r.get('stage') == 'Raw'
                and r.get('checkpoint', {}).get('num_timesteps') == 40_001_536
                and r.get('checkpoint', {}).get('sha256') == train['final_model_sha256']
                and r.get('device') == 'cpu' and r.get('torch_threads') == 4
                and r.get('optimizer_updates') == 0,
                'Invalid deterministic Raw final-model evaluation receipt.')
        for name, expected in r['files'].items():
            require(sha(owned(folder / 'evaluation/test' / name, folder)) == expected,
                    'Evaluation artifact changed.')
    return True


def worker(plan_path, job_id, phase):
    plan = read(plan_path)
    verify_plan(plan)
    job = next(j for j in plan['jobs'] if j['job_id'] == job_id)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == worker_env(job, phase)['CUDA_VISIBLE_DEVICES'],
            'Worker physical GPU/CPU environment differs.')
    folder = Path(job['job_dir'])
    try:
        with lock(folder / ('.' + phase + '.lock')):
            if receipt(job, phase):
                print('[SKIP]', job_id, phase, flush=True)
                return
            if phase == 'check':
                from table19_training import verify_job
                write(folder / 'preflight.json', verify_job(job, cpu_only=True))
                print('[CHECK PASS]', job_id, 'Train900; zero optimizer updates; no Validation/Test.', flush=True)
            elif phase == 'train':
                with lock(Path(plan['output_root']) / ('.gpu' + str(job['physical_gpu']) + '.lock')):
                    # Recheck in the worker before any CUDA/native import. The
                    # new own-GPU lock also excludes manual sibling launches.
                    gate = G.inspect_b_training(plan['suite_root'], plan['b_plan_sha256'])
                    require(gate['state'] == 'ready', gate['reason'])
                    idle = G.inspect_gpu_idle(job['gpu_uuid'], job['physical_gpu'])
                    require(idle['state'] == 'ready', idle['reason'])
                    from table19_training import train_job
                    train_job(job)
            else:
                from table19_evaluation import evaluate_job
                evaluate_job(job, read(folder / 'training_result.json'), plan['suite_root'])
            require(receipt(job, phase), 'Worker finished without a valid completion receipt.')
            print('[DONE]', job_id, phase, flush=True)
    except BaseException as exc:
        write(folder / (phase + '_failed.json'), dict(job_id=job_id, phase=phase,
            error=str(exc), error_type=type(exc).__name__, time=now()))
        raise


def start_worker(plan, job, phase):
    folder = Path(job['job_dir'])
    command = [sys.executable, str(SCRIPT), '--worker', phase, '--job', job['job_id'],
               '--plan', str(Path(plan['output_root']) / 'plan.json')]
    with (folder / (phase + '.log')).open('ab', buffering=0) as stream:
        process = subprocess.Popen(command, cwd=str(PACKAGE), env=worker_env(job, phase),
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True, close_fds=True)
    identity = process_identity(process.pid)
    require(identity is not None, 'Worker disappeared before process registration.')
    saved = dict(**identity, job_id=job['job_id'], phase=phase, started_at=now())
    write(folder / (phase + '_process.json'), saved)
    print('[START]', job['job_id'], phase, 'GPU' + str(job['physical_gpu']) if phase=='train' else 'CPU',
          'PID', process.pid, flush=True)
    return process, saved


class Queue:
    """One scheduler cycle is testable without native training or GPU access."""
    def __init__(self, plan, spawn=start_worker, b_gate=G.inspect_b_training,
                 gpu_gate=G.inspect_gpu_idle, cpu_gate=G.inspect_cpu, validate=receipt):
        self.plan, self.spawn, self.b_gate, self.gpu_gate, self.cpu_gate = plan, spawn, b_gate, gpu_gate, cpu_gate
        self.validate = validate
        self.active = {}
        self.failures = []
        self.done = {phase:set() for phase in ('check','train','test')}
        self.gates = {}

    def fail(self, job, phase, error):
        item = dict(job_id=job['job_id'], phase=phase, scope='evaluation' if phase=='test' else 'training', error=str(error))
        if item not in self.failures:
            self.failures.append(item)
            print('[EVALUATION PAUSED]' if phase=='test' else '[TRAINING PAUSED]', item, flush=True)

    def refresh(self):
        for key, (process, saved, job, phase) in list(self.active.items()):
            code = process.poll() if process is not None else (None if same_process(saved) else 0)
            if code is None:
                continue
            del self.active[key]
            try:
                require(code == 0, 'Worker exit code ' + str(code))
                require(self.validate(job, phase), 'Exited without a valid completion receipt.')
                self.done[phase].add(job['job_id'])
            except Exception as exc:
                self.fail(job, phase, exc)

    def start(self, job, phase):
        try:
            process, saved = self.spawn(self.plan, job, phase)
            self.active[(job['job_id'], phase)] = (process, saved, job, phase)
        except Exception as exc:
            self.fail(job, phase, exc)

    def tick(self):
        self.refresh()
        # The 16:30 review clarifies that "do not advance after failure" refers
        # to training. Evaluation failures are isolated from GPU dispatch.
        train_paused = any(f['scope'] == 'training' for f in self.failures)
        eval_paused = bool(self.failures)
        jobs = self.plan['jobs']
        if not train_paused and len(self.done['check']) < len(jobs):
            if not any(p=='check' for _,_,_,p in self.active.values()):
                next_job = next((j for j in jobs if j['job_id'] not in self.done['check']), None)
                if next_job:
                    self.start(next_job, 'check')
            return
        if not train_paused:
            dependency = self.b_gate(self.plan['suite_root'], self.plan['b_plan_sha256'])
            self.gates['B_training'] = dependency
            if dependency['state'] == 'ready':
                for gpu in (2,3):
                    if any(j['physical_gpu']==gpu and p=='train' for _,_,j,p in self.active.values()):
                        continue
                    job = next((j for j in jobs if j['physical_gpu']==gpu and j['job_id'] not in self.done['train']), None)
                    if not job:
                        continue
                    observed = self.gpu_gate(job['gpu_uuid'], gpu)
                    self.gates['GPU'+str(gpu)] = observed
                    if observed['state'] == 'ready':
                        self.start(job, 'train')
                        if any(f['scope'] == 'training' for f in self.failures):
                            break
        if not self.failures and not eval_paused and not any(p=='test' for _,_,_,p in self.active.values()):
            pending = next((j for j in jobs if j['job_id'] in self.done['train']
                            and j['job_id'] not in self.done['test']), None)
            if pending:
                try:
                    observed = G.cpu_wait_only(self.cpu_gate(self.plan['suite_root']))
                except Exception as exc:
                    observed = G.gate('waiting', 'CPU dependency observation failed; evaluation waits.',
                                      error=str(exc), error_type=type(exc).__name__)
                self.gates['CPU'] = observed
                if observed['state'] == 'ready':
                    self.start(pending, 'test')

    def recover(self):
        for job in self.plan['jobs']:
            folder = Path(job['job_dir'])
            for phase in ('check','train','test'):
                try:
                    valid = self.validate(job, phase)
                    if valid:
                        self.done[phase].add(job['job_id'])
                    process_file = folder / (phase + '_process.json')
                    if process_file.is_file():
                        saved = read(process_file)
                        if same_process(saved):
                            require(str(SCRIPT) in saved['args'] and '--worker' in saved['args']
                                    and saved['args'][saved['args'].index('--worker')+1] == phase
                                    and '--job' in saved['args']
                                    and saved['args'][saved['args'].index('--job')+1] == job['job_id']
                                    and str(Path(self.plan['output_root']) / 'plan.json') in saved['args'],
                                    'Live process is not this package worker.')
                            self.active[(job['job_id'], phase)] = (None, saved, job, phase)
                        elif not valid:
                            self.fail(job, phase, 'Previous worker ended without completion; inspect its log.')
                    failure_file = folder / (phase + '_failed.json')
                    if failure_file.is_file() and not valid:
                        self.fail(job, phase, read(failure_file).get('error', 'Previous failure'))
                except Exception as exc:
                    self.fail(job, phase, exc)

    def status(self):
        return dict(version=VERSION, state='waiting_or_running', supervisor_pid=os.getpid(),
            trained=sorted(self.done['train']), evaluated=sorted(self.done['test']),
            checked=sorted(self.done['check']), failures=self.failures, gates=self.gates,
            training_paused=any(f['scope'] == 'training' for f in self.failures),
            evaluation_paused=bool(self.failures),
            active=[dict(job_id=j['job_id'], phase=p, pid=saved['pid'],
                         physical_gpu=j['physical_gpu'] if p=='train' else None)
                    for _,saved,j,p in self.active.values()])


def supervise(plan):
    out = Path(plan['output_root'])
    with lock(out / '.run.lock'):
        verify_plan(plan)
        queue = Queue(plan)
        queue.recover()
        last_upload = 0.
        b_hash_checked = False
        queued_printed = False
        try:
            while True:
                # Verify old completed checkpoints once before releasing new GPU work.
                observed = G.inspect_b_training(plan['suite_root'], plan['b_plan_sha256'])
                if observed['state']=='ready' and not b_hash_checked:
                    G.verify_b_checkpoint_hashes(plan['suite_root'])
                    b_hash_checked = True
                queue.tick()
                if len(queue.done['check']) == 4 and not queued_printed:
                    print('[QUEUED] All four Train900 preflights passed. GPU2 NTERM/NCOV seed8; GPU3 NTERM/NCOV seed77.', flush=True)
                    queued_printed = True
                status = queue.status()
                complete = len(queue.done['test']) == 4 and not queue.active
                if complete:
                    status['state'] = 'completed'
                update_status(out / 'status.json', status)
                if time.monotonic()-last_upload >= 600 or complete:
                    try:
                        from table19_report import build_report
                        build_report(plan)
                    except Exception as report_error:
                        print('[REPORT SKIPPED]', type(report_error).__name__, str(report_error), flush=True)
                    make_upload(out)
                    last_upload = time.monotonic()
                if complete:
                    print('[ALL DONE] Four final40M Raw1220 evaluations completed.', flush=True)
                    break
                if queue.failures and not queue.active and (status['training_paused']
                        or len(queue.done['train']) == len(plan['jobs'])):
                    update_status(out / 'status.json', status, state='training_paused'
                                  if status['training_paused'] else 'evaluation_paused')
                    make_upload(out)
                    break
                time.sleep(15)
        except BaseException as exc:
            try:
                update_status(out / 'status.json', queue.status(), state='supervisor_stopped',
                              error=str(exc), error_type=type(exc).__name__)
            finally:
                make_upload(out)
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite-root', default=str(PACKAGE.parent))
    parser.add_argument('--plan')
    parser.add_argument('--worker', choices=['check','train','test'])
    parser.add_argument('--job')
    parser.add_argument('--supervise', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.worker:
        require(args.plan and args.job, 'Worker plan and job required.')
        worker(args.plan, args.job, args.worker)
        return
    if args.supervise:
        supervise(read(args.plan))
        return
    root = Path(args.suite_root).resolve()
    G.require_no_prior_table19_work(root)
    out = root / OUT
    out.mkdir(exist_ok=True)
    with lock(out / '.launch.lock'):
        plan = prepare(root)
        try:
            with lock(out / '.run.lock'):
                pass
        except BlockingIOError:
            print('[ALREADY RUNNING] Existing Table19 supervisor lock is held; no second queue started.')
            return
        if args.check:
            for job in plan['jobs']:
                p, _ = start_worker(plan, job, 'check')
                require(p.wait() == 0 and receipt(job,'check'), 'Preflight failed; inspect check.log.')
            make_upload(out)
            print('[CHECK PASS] All four Train900 preflights; no training/evaluation started.')
            return
        console = out / ('console_' + now().replace(':','').replace('+','_') + '.log')
        with console.open('ab', buffering=0) as stream:
            process = subprocess.Popen([sys.executable, str(SCRIPT), '--supervise', '--plan', str(out/'plan.json')],
                cwd=str(PACKAGE), env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                                           PYTHONUNBUFFERED='1'),
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True)
        write(out/'launch.json', dict(pid=process.pid, console=str(console), started_at=now()))
        print('Started Table19 waiting supervisor PID:', process.pid)
        print('Physical GPU 2/3 only; four fresh jobs; six B training jobs must complete first.')
        print('Console:', console)
        print('Status:', out/'status.json')
        print('Next upload:', out/'NEXT_UPLOAD.zip')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('[STOP]', type(exc).__name__, str(exc), flush=True)
        raise

"""Observe existing experiment completion; never signal or mutate them."""
from __future__ import annotations
from pathlib import Path
from contextlib import contextmanager
import fcntl
import os
import subprocess
import time
from table19_common import B_OUT, require, read, sha, lock, process_identity

EXPECTED_B = {f'B{b}_seed{s}' for b in (1, 2, 4) for s in (8, 77)}


def gate(state, reason, **details):
    return dict(state=state, reason=reason, **details)


def require_no_prior_table19_work(suite_root):
    """A new-version package never silently duplicates or adopts v1 work."""
    from prior_cpu_gate import probe_existing_lock
    prior = Path(suite_root) / 'exp_TABLE19_MATCHED_40M_seed8_77_gpu23_v1'
    if not prior.exists():
        return
    for name in ('.launch.lock', '.run.lock'):
        observed = probe_existing_lock(prior / name)
        require(observed['state'] in ('missing', 'released'),
                'Prior Table19 v1 lock is held or unreadable; v1.1 did not start: ' + str(prior / name))
    for case in ('NTERM', 'NCOV'):
        for seed in (8, 77):
            folder = prior / f'{case}_seed{seed}'
            observed = probe_existing_lock(folder / '.check.lock')
            require(observed['state'] in ('missing', 'released'),
                    'Prior Table19 v1 preflight is active or unreadable; v1.1 did not start.')
            # A process marker survives a supervisor crash. Its presence for a
            # training/test phase means work may exist even without a receipt.
            for name in ('train_process.json', 'test_process.json', 'training_result.json',
                         'evaluation_test_result.json', 'train_failed.json', 'test_failed.json'):
                require(not (folder / name).exists(),
                        'Prior Table19 v1 work exists; no automatic rerun or migration: ' + str(folder / name))


def inspect_b_training(suite_root, plan_sha=None):
    """Require all six completed training receipts, independent of B eval errors."""
    root = Path(suite_root) / B_OUT
    try:
        if not (root / 'plan.json').is_file():
            return gate('waiting', 'B plan is not present.')
        if plan_sha:
            require(sha(root / 'plan.json') == plan_sha, 'The frozen B plan changed.')
        plan = read(root / 'plan.json')
        jobs = {j['job_id']: j for j in plan['jobs']}
        require(set(jobs) == EXPECTED_B, 'B queue is not the registered six-job matrix.')
        status = read(root / 'status.json') if (root / 'status.json').is_file() else {}
        if status.get('training_paused'):
            return gate('failed', 'B training is paused; new ablation training is held.',
                        failures=status.get('failures', []))
        pending = []
        for name, job in jobs.items():
            require(job['physical_gpu'] in (2, 3), 'B physical GPU changed.')
            folder = root / name
            require(Path(job['job_dir']).resolve() == folder.resolve(), 'B job folder changed.')
            receipt = folder / 'training_result.json'
            if not receipt.is_file():
                pending.append(name)
                continue
            r = read(receipt)
            require(r.get('state') == 'completed' and r.get('job_id') == name
                    and r.get('seed') == job['seed'] and r.get('B') == job['B']
                    and r.get('actual_timesteps') == 40_001_536
                    and r.get('status', {}).get('ppo_epoch_counter') == 19532,
                    'Invalid B completed training receipt: ' + name)
            model = Path(r['final_model']).resolve()
            require(folder.resolve() in model.parents and model.is_file(),
                    'B final checkpoint is missing or outside its experiment.')
            # Strong provenance is checked once at launch through plan SHA; the
            # model contents are never loaded here. Final hash is checked before
            # this gate first releases each fresh Table19 job in the manager.
        if pending:
            return gate('waiting', 'Waiting for all six B training receipts.', pending=pending)
        return gate('ready', 'All six B training receipts are complete.')
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return gate('failed', 'B dependency inspection: ' + str(exc))


def verify_b_checkpoint_hashes(suite_root):
    root = Path(suite_root) / B_OUT
    for name in sorted(EXPECTED_B):
        record = read(root / name / 'training_result.json')
        require(sha(record['final_model']) == record['final_model_sha256'],
                'B checkpoint hash changed: ' + name)


def gpu_inventory():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid',
        '--format=csv,noheader,nounits'], text=True, timeout=20)
    inventory = {}
    for line in text.splitlines():
        index, uuid = (x.strip() for x in line.split(',', 1))
        if int(index) in (2, 3):
            require(uuid.startswith('GPU-'), 'Malformed GPU UUID.')
            inventory[int(index)] = uuid
    require(set(inventory) == {2, 3}, 'Physical GPUs 2 and 3 are both required.')
    return inventory


def gpu_compute_processes():
    text = subprocess.check_output(['nvidia-smi', '--id=2,3',
        '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'],
        text=True, timeout=20)
    result = []
    for line in text.splitlines():
        if not line.strip():
            continue
        uuid, pid = (x.strip() for x in line.split(',', 1))
        require(uuid.startswith('GPU-') and pid.isdigit(), 'Unrecognized compute process response.')
        result.append(dict(gpu_uuid=uuid, pid=int(pid)))
    return result


def inspect_gpu_idle(expected_uuid, physical_gpu):
    try:
        require(physical_gpu in (2, 3), 'Only physical GPU 2 or 3 is permitted.')
        current = gpu_inventory()
        require(current[physical_gpu] == expected_uuid, 'Physical GPU UUID mapping changed.')
        active = [r for r in gpu_compute_processes() if r['gpu_uuid'] == expected_uuid]
        return gate('waiting' if active else 'ready',
                    'Active compute process present.' if active else 'Assigned GPU has no active compute process.',
                    active=active, physical_gpu=physical_gpu)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        return gate('failed', 'GPU observation failed; no launch: ' + str(exc))


def cpu_wait_only(observed):
    """A dependency problem holds evaluation, never records a worker failure."""
    if not isinstance(observed, dict):
        return gate('waiting', 'CPU dependency observation is not a JSON object.',
                    observed_type=type(observed).__name__)
    result = dict(observed)
    if result.get('state') == 'ready':
        return result
    prior_state = result.get('state', 'missing')
    result['state'] = 'waiting'
    result.setdefault('observed_state', prior_state)
    result.setdefault('reason', 'CPU dependency is not ready; evaluation waits.')
    return result


def _complete_file(folder, filename, label):
    path = folder / filename
    if not path.is_file():
        return gate('waiting', label + ' completion not available.')
    state = read(path)
    if state.get('state') != 'completed':
        return gate('waiting', label + ' has not completed; evaluation waits.',
                    observed_state=state.get('state', 'missing'),
                    phase=state.get('phase'), error=state.get('error'))
    return gate('ready', label + ' completed.')


def inspect_cpu(suite_root):
    """Wait for selectors, yield to active B CPU workers, then use shared lock.

    Neither JLS completion nor all B final evaluations are dependencies. The
    frozen prior inspector also verifies controls/beta/baseline completion and
    observes B check/test workers and locks. Its stopped/unknown/error states
    are reported as waiting, never converted into Table19 worker failures.
    The existing B queue does not share our lock: this is a read-only boundary
    check, not an atomic reservation against an independently starting B job.
    """
    root = Path(suite_root).resolve()
    try:
        from prior_cpu_gate import inspect_mask_cpu_work, probe_existing_lock
        old = cpu_wait_only(inspect_mask_cpu_work(root))
        if old['state'] != 'ready':
            return old
        b_path = root / B_OUT / 'status.json'
        if not b_path.is_file():
            return gate('waiting', 'B status is unavailable; CPU evaluation waits.', path=str(b_path))
        b_state = read(b_path)
        if not isinstance(b_state, dict):
            return gate('waiting', 'B status is not a JSON object; CPU evaluation waits.', path=str(b_path))
        normal_states = {'waiting_or_running', 'running', 'completed', 'waiting_cpu', 'waiting'}
        active = b_state.get('active', [])
        if (b_state.get('state') not in normal_states or not isinstance(active, list)
                or any(not isinstance(item, dict) or item.get('phase') in
                       ('test', 'check', 'evaluate', 'evaluation') for item in active)):
            return gate('waiting', 'B status is stopped/unknown or reports active CPU work; evaluation waits.',
                        observed_state=b_state.get('state'), active=active, path=str(b_path))
        selectors = _complete_file(root / 'exp_SELECTORS_CPU_v2',
                                   'status.json', 'Selector CPU')
        if selectors['state'] != 'ready':
            return selectors
        observed = probe_existing_lock(root / 'exp_SELECTORS_CPU_v2' / '.queue.lock')
        if observed['state'] == 'held':
            return gate('waiting', 'Selector CPU lock remains held.', lock=observed)
        if observed['state'] == 'error':
            return gate('waiting', 'Cannot observe selector CPU lock; evaluation waits.', lock=observed)
        active = []
        for child in Path('/proc').iterdir():
            if not child.name.isdigit() or int(child.name) == os.getpid():
                continue
            process = process_identity(int(child.name))
            if not process or process['state'] == 'Z':
                continue
            args = process['args']
            relevant = any(Path(x).name in ('launch_mask_only.py', 'run_mask_only.py')
                           for x in args)
            if relevant and any(str(root) in x for x in args):
                active.append(dict(pid=process['pid'], args=args))
        if active:
            return gate('waiting', 'Selector CPU process remains active.', active=active)
        return gate('ready', 'Selectors completed and no B CPU worker is observed; shared map lock still required.',
                    exclusive_cpu_reservation=False)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return gate('waiting', 'CPU dependency inspection could not complete; evaluation waits.',
                    error=str(exc), error_type=type(exc).__name__)


@contextmanager
def map_cpu_slot(suite_root, on_wait=None, poll_seconds=15.):
    """Share one map at a time with the new900 evaluator; no fairness claim."""
    target = Path(suite_root) / 'exp_DEC01_CPU_COORDINATION_v1' / '.cpu.lock'
    require(not target.parent.is_symlink() and not target.is_symlink(), 'Symlink CPU coordination path refused.')
    target.parent.mkdir(exist_ok=True)
    with target.open('a+b') as stream:
        while True:
            observed = cpu_wait_only(inspect_cpu(suite_root))
            if on_wait:
                on_wait(observed)
            if observed['state'] == 'ready':
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if on_wait:
                        on_wait(gate('waiting', 'New900/Table19 shared CPU map slot is held.'))
                else:
                    observed = cpu_wait_only(inspect_cpu(suite_root))
                    if observed['state'] == 'ready':
                        try:
                            yield
                        finally:
                            fcntl.flock(stream, fcntl.LOCK_UN)
                        return
                    fcntl.flock(stream, fcntl.LOCK_UN)
            time.sleep(poll_seconds)

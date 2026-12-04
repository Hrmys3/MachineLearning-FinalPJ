"""Sequential development-layout evaluation with isolated server/client processes."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]


def main(args):
    if len(set(args.layouts)) != len(args.layouts) or not args.layouts or any(i not in range(10) for i in args.layouts):
        raise ValueError('unique development layouts 0..9 required')
    if args.isolate_cuda and args.sim_index != 0:
        raise ValueError('isolation requires physical simulation GPU 0')
    if args.policy_gpu == args.sim_gpu:
        raise ValueError('policy and simulation GPUs must differ')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    plan = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (out / 'parameters.json').write_text(json.dumps(plan, indent=2))
    shutil.copy2(__file__, out / 'runner_source.py')
    rows = []
    def save():
        result = {'planned_denominator': len(args.layouts), 'attempted': len(rows), 'rounds': rows,
                  'native_successes': sum(bool(r.get('native_task_success')) for r in rows),
                  'coverage_successes': sum(bool(r.get('coverage_sustained_success')) for r in rows)}
        (out / 'result.json').write_text(json.dumps(result, indent=2))
    save()
    for layout in args.layouts:
        dest = out / f'layout_{layout:02d}'
        dest.mkdir()
        row = {'layout': layout, 'ok': False}
        server = None
        try:
            command = [str(args.policy_python), 'scripts/pusht/checks/serve_act_policy.py',
                       '--evaluation', '--max-actions', '600', '--checkpoint', 'best',
                       '--execution-horizon', str(args.execution_horizon), '--checkpoint-dir', str(args.checkpoint_dir.resolve()),
                       '--gpu-uuid', args.policy_gpu, '--output', str(dest / 'server')]
            limits = ['--max-existing-gpu-mib', str(args.max_existing_gpu_mib),
                      '--max-existing-gpu-utilization', str(args.max_existing_gpu_utilization)]
            command += limits
            with (dest / 'server.log').open('w') as log:
                server = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 120
            port_file = dest / 'server/port.json'
            while not port_file.exists():
                if server.poll() is not None:
                    raise RuntimeError(f'server startup exit={server.returncode}')
                if time.monotonic() > deadline:
                    raise TimeoutError('server readiness')
                time.sleep(.5)
            port = json.loads(port_file.read_text())['url'].rsplit(':', 1)[1]
            client_command = [str(args.sim_python), 'scripts/pusht/eval/eval_act_one.py', '--layout-id', str(layout),
                       '--checkpoint', 'best', '--checkpoint-dir', str(args.checkpoint_dir.resolve()),
                       '--server-protocol', str(dest / 'server/protocol.json'), '--device-id', str(args.sim_index),
                       '--gpu-uuid', args.sim_gpu, '--port', port, '--output', str(dest / 'client')]
            client_command += limits
            if args.isolate_cuda:
                client_command.append('--isolate-cuda')
            env = dict(os.environ); env.pop('CUDA_VISIBLE_DEVICES', None)
            with (dest / 'client.log').open('w') as log:
                completed = subprocess.run(client_command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
            row['client_exit_code'] = completed.returncode
            result_file = dest / 'client/result.json'
            if result_file.exists():
                details = json.loads(result_file.read_text())
                for key in ('ok', 'completed_actions', 'native_task_success', 'coverage_sustained_success',
                            'coverage_max', 'coverage_final', 'failure_reason', 't_translation_m', 'error'):
                    if key in details:
                        row[key] = details[key]
            if completed.returncode:
                row['ok'] = False
        except Exception as exc:
            row['error'] = repr(exc)
        finally:
            if server is not None:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        server.kill(); server.wait()
                row['server_exit_code'] = server.returncode
            rows.append(row); save()
        print(json.dumps(row), flush=True)
        if not row['ok']:
            # Do not consume further resets after a resource or infrastructure failure.
            break


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--policy-python', type=Path, required=True)
    p.add_argument('--sim-python', type=Path, required=True)
    p.add_argument('--policy-gpu', required=True)
    p.add_argument('--sim-gpu', required=True)
    p.add_argument('--sim-index', type=int, required=True)
    p.add_argument('--execution-horizon', type=int, default=50)
    p.add_argument('--isolate-cuda', action='store_true', help='only physical simulation GPU 0 is supported')
    p.add_argument('--max-existing-gpu-mib', type=int, default=9)
    p.add_argument('--max-existing-gpu-utilization', type=int, default=0)
    p.add_argument('--layouts', type=int, nargs='+', default=list(range(10)))
    main(p.parse_args())

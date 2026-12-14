"""Push-T 官方布局分组评测。每个布局启动一对独立服务和仿真进程。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from mlpj.pusht.decoder import add_decoder_argument, training_layer

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / "configs/pusht/eval_protocol_v1.yaml"
DEVELOPMENT = list(range(10))
FINAL_TEST = list(range(10, 30))
MAX_ACTIONS = 600


def parse_args(description, final_test, argv=None):
    parser = argparse.ArgumentParser(description=description)
    add_decoder_argument(parser)
    parser.add_argument("--checkpoint-dir", type=Path, required=True, help="训练输出目录，固定使用 best")
    parser.add_argument("--output", type=Path, required=True, help="本组评测的新输出目录")
    parser.add_argument("--policy-python", type=Path, required=True)
    parser.add_argument("--sim-python", type=Path, required=True)
    parser.add_argument("--policy-gpu", required=True, help="策略 GPU 的完整 UUID")
    parser.add_argument("--sim-gpu", required=True, help="仿真 GPU 的完整 UUID")
    parser.add_argument("--sim-index", type=int, required=True, help="仿真 GPU 的物理编号")
    parser.add_argument("--execution-horizon", type=int, default=50, help="服务端每块执行长度 1–50，默认 50")
    parser.add_argument("--isolate-cuda", action="store_true", help="仅适用于物理仿真 GPU 0")
    parser.add_argument("--max-existing-gpu-mib", type=int, default=9)
    parser.add_argument("--max-existing-gpu-utilization", type=int, default=0)
    if final_test:
        parser.set_defaults(layouts=FINAL_TEST, layout_set="final_test")
    else:
        parser.add_argument("--layouts", type=int, nargs="+", default=DEVELOPMENT)
        parser.set_defaults(layout_set="development")
    args = parser.parse_args(argv)
    if not final_test and (len(set(args.layouts)) != len(args.layouts)
                           or any(i not in DEVELOPMENT for i in args.layouts)):
        parser.error("unique development layouts 0..9 required")
    if args.sim_index < 0 or (args.isolate_cuda and args.sim_index != 0):
        parser.error("invalid simulation GPU index (isolation requires physical GPU 0)")
    if args.policy_gpu == args.sim_gpu:
        parser.error("policy and simulation GPUs must differ")
    if not 1 <= args.execution_horizon <= 50:
        parser.error("execution horizon must be in 1..50")
    if args.max_existing_gpu_mib < 0 or not 0 <= args.max_existing_gpu_utilization <= 100:
        parser.error("invalid GPU usage limits")
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    args.output = args.output.resolve()
    return args


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def freeze_plan(args):
    import yaml

    frozen = args.output / PROTOCOL.name
    shutil.copy2(PROTOCOL, frozen)
    protocol = yaml.safe_load(frozen.read_text())
    if (protocol["layout_sets"]["development"] != DEVELOPMENT
            or protocol["layout_sets"]["final_test"] != FINAL_TEST
            or protocol["max_policy_actions"] != MAX_ACTIONS
            or protocol["prediction_chunk"] != 50 or protocol["execute_per_request"] != 1):
        raise ValueError("layout sets or action protocol differ from Push-T v1")
    training = yaml.safe_load((args.checkpoint_dir / "parameters.yaml").read_text())
    layer = training_layer(args.checkpoint_dir, training, args.decoder_output_layer)
    plan = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    plan.update(max_actions=MAX_ACTIONS, protocol_sha256=digest(frozen), budget=training.get("budget"),
                decoder_output_layer=layer, parameters_sha256=digest(args.checkpoint_dir / "parameters.yaml"),
                checkpoint_name="policy_best.ckpt", checkpoint_sha256=digest(args.checkpoint_dir / "policy_best.ckpt"),
                stats_sha256=digest(args.checkpoint_dir / "dataset_stats.pkl"))
    (args.output / "parameters.json").write_text(json.dumps(plan, indent=2) + "\n")
    shutil.copy2(__file__, args.output / "runner_source.py")
    return plan


def validate_final_client(args):
    """只接受组运行器按完整最终组清单派发的对应客户端。"""
    plan_path = args.final_plan.resolve()
    plan = json.loads(plan_path.read_text())
    progress = json.loads((plan_path.parent / "result.json").read_text())
    dest = plan_path.parent / f"layout_{args.layout_id:02d}"
    if (plan["layout_set"] != "final_test" or plan["layouts"] != FINAL_TEST
            or progress["layout_set"] != "final_test" or progress["failed_layouts"]
            or progress["unattempted_layouts"][:1] != [args.layout_id]
            or args.layout_id not in FINAL_TEST or plan["max_actions"] != MAX_ACTIONS
            or args.checkpoint != "best" or plan["checkpoint_name"] != "policy_best.ckpt"
            or plan["checkpoint_dir"] != str(args.checkpoint_dir.resolve())
            or plan["output"] != str(plan_path.parent) or plan["protocol_sha256"] != digest(PROTOCOL)
            or args.output.resolve() != dest / "client"
            or args.server_protocol.resolve() != dest / "server/protocol.json"):
        raise ValueError("client does not match the complete final test plan")


def summary(args, rows):
    """异常和未尝试的布局计入分母，不采纳异常轮的临时成功标志。"""
    total = len(args.layouts)
    completed = [row for row in rows if row["ok"]]
    result = {"layout_set": args.layout_set, "planned_denominator": total,
              "ok": len(completed) == total, "attempted": len(rows), "completed": len(completed),
              "failed_layouts": [row["layout"] for row in rows if not row["ok"]],
              "unattempted_layouts": args.layouts[len(rows):], "rounds": rows}
    native = sum(row["native_task_success"] for row in completed)
    coverage = sum(row["coverage_sustained_success"] for row in completed)
    joint = sum(row["native_task_success"] and row["coverage_sustained_success"] for row in completed)
    for name, count in (("native", native), ("coverage", coverage), ("joint", joint)):
        result[name + "_successes"] = count
        result[name + "_success_rate"] = count / total
    return result


def wait_for_server(server, dest, plan):
    deadline = time.monotonic() + 120
    port_file = dest / "server/port.json"
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"server startup exit={server.returncode}")
        if time.monotonic() > deadline:
            raise TimeoutError("server readiness")
        try:
            port = json.loads(port_file.read_text())["url"].rsplit(":", 1)[1]
            break
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(.5)
    protocol = json.loads((dest / "server/protocol.json").read_text())
    for key in ("checkpoint_name", "checkpoint_sha256", "stats_sha256", "parameters_sha256",
                "decoder_output_layer", "execution_horizon", "max_actions"):
        if protocol[key] != plan[key]:
            raise ValueError(f"server {key} differs from frozen group plan")
    if digest(PROTOCOL) != plan["protocol_sha256"]:
        raise ValueError("evaluation protocol changed during the run")
    return port


def run_layout(args, plan, row):
    layout = row["layout"]
    dest = args.output / f"layout_{layout:02d}"
    dest.mkdir()
    common = ["--checkpoint", "best", "--checkpoint-dir", str(args.checkpoint_dir),
              "--max-existing-gpu-mib", str(args.max_existing_gpu_mib),
              "--max-existing-gpu-utilization", str(args.max_existing_gpu_utilization)]
    command = [str(args.policy_python), "scripts/pusht/checks/serve_act_policy.py", *common,
               "--decoder-output-layer", str(plan["decoder_output_layer"]),
               "--evaluation", "--max-actions", str(MAX_ACTIONS), "--execution-horizon", str(args.execution_horizon),
               "--gpu-uuid", args.policy_gpu, "--output", str(dest / "server")]
    with (dest / "server.log").open("w") as log:
        server = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    try:
        port = wait_for_server(server, dest, plan)
        client = [str(args.sim_python), "scripts/pusht/eval/eval_act_one.py", *common,
                  "--layout-id", str(layout), "--server-protocol", str(dest / "server/protocol.json"),
                  "--device-id", str(args.sim_index), "--gpu-uuid", args.sim_gpu,
                  "--port", port, "--output", str(dest / "client")]
        if args.layout_set == "final_test":
            client += ["--final-plan", str(args.output / "parameters.json")]
        if args.isolate_cuda:
            client.append("--isolate-cuda")
        env = dict(os.environ)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        with (dest / "client.log").open("w") as log:
            process = subprocess.run(client, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        row["client_exit_code"] = process.returncode
        details = json.loads((dest / "client/result.json").read_text())
        for key in ("completed_actions", "native_task_success", "native_first_success_action",
                    "coverage_sustained_success", "coverage_first_sustained_action", "coverage_hold_status",
                    "coverage_max", "coverage_final", "failure_reason", "terminated_early", "t_translation_m",
                    "error", "exception", "video_error", "close_error"):
            if key in details:
                row[key] = details[key]
        if process.returncode or not details["ok"]:
            raise RuntimeError(f"client failed, exit={process.returncode}")
        if (details["layout_id"] != layout or details["planned_actions"] != MAX_ACTIONS
                or not 0 < details["completed_actions"] <= MAX_ACTIONS
                or (details["completed_actions"] < MAX_ACTIONS and not details["native_end_flag"])
                or not isinstance(details.get("native_task_success"), bool)
                or not isinstance(details.get("coverage_sustained_success"), bool)):
            raise ValueError("invalid or incomplete client result")
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        row["server_exit_code"] = server.returncode
    served = json.loads((dest / "server/result.json").read_text())
    if server.returncode or not served["ok"] or served["action_requests"] != row["completed_actions"]:
        raise RuntimeError(f"server failed or action count disagrees, exit={server.returncode}")
    row["ok"] = True


def main(*, description, final_test, argv=None):
    args = parse_args(description, final_test, argv)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []

    def save(**extra):
        result = summary(args, rows)
        result.update(extra)
        temp = args.output / "result.json.tmp"
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(args.output / "result.json")

    save()
    try:
        plan = freeze_plan(args)
    except Exception as exc:
        save(preflight_error=repr(exc))
        raise
    for layout in args.layouts:
        row = {"layout": layout, "ok": False}
        try:
            run_layout(args, plan, row)
        except KeyboardInterrupt as exc:
            row["runner_error"] = repr(exc)
            raise
        except Exception as exc:
            row["runner_error"] = repr(exc)
        finally:
            rows.append(row)
            save()
        print(json.dumps(row), flush=True)
        if not row["ok"]:
            # 基础设施异常后停止，未尝试的布局仍保留在原计划分母。
            return 1
    return 0

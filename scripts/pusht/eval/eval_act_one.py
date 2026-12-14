"""按冻结协议评测一个 Push-T 开发布局 0–9，保留失败记录。"""

import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts/pusht/checks"), str(ROOT / "src")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device-id", type=int, required=True)
    parser.add_argument("--isolate-cuda", action="store_true")
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--max-existing-gpu-mib", type=int, default=9)
    parser.add_argument("--max-existing-gpu-utilization", type=int, default=0)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--layout-id", type=int, default=0)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--server-protocol", type=Path, required=True)
    parser.add_argument("--final-plan", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.device_id < 0 or not 1 <= args.port <= 65535:
        parser.error("invalid GPU index or port")
    if args.final_plan is None and args.layout_id not in range(10):
        parser.error("single-layout evaluation is restricted to development layouts 0..9")
    args.steps = 600
    args.evaluation = True
    args.verify_layout_file = True
    already_exists = args.output.exists()
    try:
        from check_act_eval_link import main
        if args.final_plan is not None:
            from mlpj.pusht.eval_batch import validate_final_client
            validate_final_client(args)
        raise SystemExit(main(args, final_test=args.final_plan is not None))
    except Exception as exc:
        if not already_exists and args.output.is_dir() and not (args.output / "result.json").exists():
            (args.output / "result.json").write_text(json.dumps({
                "ok": False, "layout_id": args.layout_id, "planned_actions": 600,
                "completed_actions": 0, "native_task_success": False,
                "coverage_sustained_success": False, "failure_reason": "preflight_or_startup_exception",
                "terminated_early": True, "planned_denominator": 1,
                "exception": repr(exc), "steps": []}, indent=2) + "\n")
        traceback.print_exc()
        raise SystemExit(1)

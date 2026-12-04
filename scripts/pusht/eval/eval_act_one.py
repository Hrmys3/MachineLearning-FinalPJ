"""按冻结协议评测一个Push-T开发布局，保留全部计划轮次与失败记录。"""

import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/pusht/checks"))

from check_act_eval_link import main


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
    args = parser.parse_args()
    if args.device_id < 0 or not 1 <= args.port <= 65535:
        parser.error("invalid GPU index or port")
    args.steps = 600
    args.evaluation = True
    already_exists = args.output.exists()
    try:
        raise SystemExit(main(args))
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

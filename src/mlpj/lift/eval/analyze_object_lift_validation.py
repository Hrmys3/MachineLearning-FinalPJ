"""完整300轮跨类型结果核验；不把选择性子集或未完成结果当完整评测。"""

import argparse
import csv
import json
from pathlib import Path

from mlpj.lift.eval.lift_protocol import FirstLiftMetric
from mlpj.lift.eval.run_act_validation import lift_step_summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {}
    fields = ["success_any", "stable_native_success_10_steps", "success_final", "first_lift_hold_success"]
    for kind in ["box", "cylinder", "sphere"]:
        root = args.input / kind
        metrics = json.loads((root / "metrics.json").read_text())
        if metrics["completed"] != 100 or metrics["process_failures"] != 0:
            raise ValueError(f"{kind}未完整完成100轮")
        native = []
        geo = []
        failures = []
        for i in range(100):
            path = root / f"episode_{i:04d}"
            r = json.loads((path / "result.json").read_text())
            c = json.loads((path / "config.json").read_text())
            if r["object_variant"]["kind"] != kind or c["verified_compiled_object"]["mass"] <= 0:
                raise ValueError("物体核验不一致")
            rows = list(csv.DictReader((path / "steps.csv").open()))
            if len(rows) != 100:
                raise ValueError("步数不完整")
            for field, target, coll in [
                ("native_success", r, native),
                ("geometric_success", r["geometric_metrics"], geo),
            ]:
                m = FirstLiftMetric()
                streak = maximum = 0
                seq = [bool(int(row[field])) for row in rows]
                for value in seq:
                    m.update(value)
                    streak = streak + 1 if value else 0
                    maximum = max(maximum, streak)
                assert all(target[k] == v for k, v in m.result().items())
                assert target["success_any"] == any(seq) and target["success_final"] == seq[-1]
                assert target["stable_native_success_10_steps"] == (maximum >= 10)
                coll.append(target)
            if not r["first_lift_hold_success"] or not r["success_final"]:
                failures.append(
                    dict(
                        episode_id=i,
                        hold_status=r["first_lift_hold_status"],
                        first_lift_step=r["first_lift_step"],
                        final=r["success_final"],
                        first_loss=r["first_native_failure_after_success"],
                    )
                )

        def summarize(rows):
            return dict(
                counts={f: sum(r[f] for r in rows) for f in fields},
                lift_latency=lift_step_summary(rows, "first_lift_step", 100, 20),
                hold_status={
                    s: sum(r["first_lift_hold_status"] == s for r in rows)
                    for s in ["success", "height_condition_lost", "insufficient_window", "no_confirmed_lift"]
                },
            )

        result[kind] = dict(
            native=summarize(native),
            geometric=summarize(geo),
            failures=failures,
            wall_seconds=json.loads((root / "performance.json").read_text())["script_wall_seconds"],
        )
        assert all(result[kind]["native"]["counts"][f] == metrics["counts"][f] for f in fields)
        assert all(
            result[kind]["geometric"]["counts"][f] == metrics["geometric_metrics"]["counts"][f]
            for f in fields
        )
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

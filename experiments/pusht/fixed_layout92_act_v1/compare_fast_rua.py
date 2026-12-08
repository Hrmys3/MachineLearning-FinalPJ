"""Compare the three planned development pairs, retaining missing and failed runs."""
import argparse
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def yaw(pose):
    w, x, y, z = pose[3:]
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def angle_change(a, b):
    delta = yaw(b)-yaw(a)
    return math.degrees(math.atan2(math.sin(delta), math.cos(delta)))


def inspect(run, model):
    if not (run/"verified.json").is_file():
        return {"complete": False, "directory_exists": run.is_dir()}
    result = read(run/"verified.json")
    result["complete"] = True
    protocol = read(run/"server/protocol.json")
    if ("fast_rua" in protocol) != model:
        raise ValueError(f"Unexpected selector in {run}")
    data = read(run/"client/result.json")
    result["initial_objects"] = data["initial"]["objects"]
    result["dual"] = bool(result["native"] and result["sustained"])
    rows = data["steps"]
    result["max_lift_mm"] = 1000*max(row["coverage"]["lift_from_initial_m"] for row in rows)
    events = [json.loads(line) for line in (run/"server/action_events.jsonl").read_text().splitlines()]
    starts = []
    for i, event in enumerate(events):
        skill = event["components"]["push_skill"]
        if skill["strokes"] > len(starts):
            assert skill["strokes"] == len(starts)+1
            starts.append(i)
    strokes = []
    for j, start in enumerate(starts):
        end = starts[j+1]-1 if j+1 < len(starts) else len(rows)-1
        before = rows[start]["before"]["objects"]["t"]
        after = rows[end]["after"]["objects"]["t"]
        prior_cov = rows[start-1]["coverage"]["coverage"] if start else data["coverage_initial"]
        event = events[start]
        stroke = dict(first_action=start+1, last_action=end+1, template=event["components"]["push_skill"]["mode"],
                      coverage_delta=rows[end]["coverage"]["coverage"]-prior_cov, yaw_delta_deg=angle_change(before,after))
        if model:
            stem = f'stroke_{j:04d}_t{event["model_t_before"]:04d}'
            folder = run/"server/fast_rua_decisions"/stem
            attempts = sorted(folder.glob("attempt_*.json"))
            reply = read(attempts[-1])
            assert reply["choice"]["template_id"] == stroke["template"]
            stroke.update(expected_rotation=reply["choice"]["rotation"], seconds=reply["seconds"], attempts=len(attempts))
        strokes.append(stroke)
    result["strokes"] = strokes
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    args = parser.parse_args()
    pairs = []
    for layout in (5, 3, 2):
        a = inspect(args.suite/f"control_{layout}", False)
        b = inspect(args.suite/f"rua_{layout}", True)
        if a["complete"] and b["complete"]:
            for key in ("layout_sha256", "head_sha256", "initial_objects"):
                assert a[key] == b[key], (layout, key)
        pairs.append(dict(layout=layout, control=a, rua=b))
    report = dict(planned_per_arm=3, pairs=pairs)
    for key in ("control", "rua"):
        report[key] = {name:sum(bool(pair[key].get(name)) for pair in pairs)
                       for name in ("complete","native","sustained","dual")}
    (args.suite/"comparison.json").write_text(json.dumps(report,indent=2))
    print(report["control"],report["rua"])


if __name__ == "__main__":
    main()

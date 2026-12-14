"""Join camera updates by action number; select outcomes from per-action truth."""
import csv
import json
from pathlib import Path

checks = Path("outputs/pusht/checks")
screen = checks / "home_recovery_screen_v1"
runs = json.loads((screen / "summary.json").read_text())["runs"]


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


fused = {(r["group"], r["directory"], int(r["step"])): r for r in rows(screen / "observations.csv")}
wrist = rows(checks / "home_recovery_wrist_checked_v1/observations.csv")
primary = {r["layout"]: r["path"] for r in runs if r["group"] == "release"}
for r in rows(checks / "home_recovery_views_v1/views.csv"):
    if r["view"] == "cam_right_wrist":
        wrist.append(dict(r, path=primary[int(r["layout"])]))

for run in runs:
    entry = run["home_step"]
    if entry is None:
        continue
    path = Path(run["path"])
    steps = json.loads((path / "client/result.json").read_text())["steps"]
    window = steps[entry-1:entry+9]
    if len(window) != 10 or any(s["coverage"]["coverage"] >= .8 for s in window):
        continue
    updates = [r for r in wrist if r["path"] == str(path)]
    assert [int(r["step"]) for r in updates] == [i for i in range(entry+1, len(steps)+1) if (i-1)%4 == 0]
    trusted = low = streak = longest = plans = both = 0
    for r in updates:
        f = fused[run["group"], path.name, int(r["step"])]
        accept = r["accepted"] == "True"
        below = accept and float(r["coverage"]) < .78
        streak = streak+1 if below else 0
        longest = max(longest, streak)
        plan = f["valid"] == "True" and f["would_reenter_home"] == "False"
        trusted += accept
        low += below
        plans += plan
        both += streak >= 3 and plan
    print(run["group"], run["layout"], path.name, entry, len(steps)-entry+1, len(updates),
          trusted, low, longest, plans, both)

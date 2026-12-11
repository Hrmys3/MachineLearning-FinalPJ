"""Run the two preregistered natural-reset pairs after a failed fidelity test."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "act_prior_ablation_v1"))
from run_parallel import endpoints, idle_devices, ports_free
from run_pairs import CONTROL, HEAD, ROOT, digest, write
from score_probe import summarize


def pair(suite, rep, gpu, slot, conditions):
    out = []
    for condition in conditions:
        name = f"pair{rep}_{condition}"
        path = suite / name
        while gpu not in dict(idle_devices()).values() or not ports_free(endpoints(slot)):
            time.sleep(10)
        cmd = ["bash", str(CONTROL/"run_development.sh"), "39", str(HEAD), gpu, str(path)]
        if condition == "on":
            cmd.append("--recover-home")
        with (suite/(name+".log")).open("x") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, PUSHT_STREAM_SLOT=str(slot), PUSHT_EVAL_STEPS="1500")).returncode
        row = dict(name=name, gpu=gpu, returncode=code, verified=False)
        if code == 0 and (path/"verified.json").exists():
            row.update(summarize(path), verified=True)
            assert row["enabled"] == (condition == "on")
            client = json.loads((path/"client/result.json").read_text())
            visits = row["home_visits"]
            row["first_home_ten_low"] = None
            if visits:
                start = visits[0]["entry"] - 1
                window = client["steps"][start:start+10]
                if len(window)==10:
                    row["first_home_ten_low"] = all(s["coverage"]["coverage"]<.8 for s in window)
        out.append(row)
        write(suite/f"pair{rep}.json",out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite",type=Path)
    parser.add_argument("fidelity",type=Path)
    parser.add_argument("gpus",nargs=2)
    args = parser.parse_args()
    assert len(set(args.gpus)) == 2
    scores = json.loads(args.fidelity.read_text())
    assert len(scores)==3 and any(not result["passed"] for result in scores.values())
    suite = args.suite.resolve()
    suite.mkdir(parents=True,exist_ok=False)
    plan = HERE/"NATURAL_RESETS.md"
    shutil.copy2(plan,suite/plan.name)
    paths = [*CONTROL.glob("*.py"), CONTROL/"run_development.sh", ROOT/"scripts/pusht/checks/check_act_eval_link.py",
             HERE/"run_natural.py", HERE/"score_probe.py", HERE/"../retract_yaw_v1/score.py"]
    (suite/"source").mkdir()
    for p in paths:
        shutil.copy2(p,suite/"source"/p.name)
    assets = json.loads((ROOT/"configs/pusht/diverse_diagnostic_inputs.json").read_text())["artifacts"]
    assert all(digest(ROOT/p)==h for p,h in assets.items())
    orders = [("on","off"),("off","on")]
    write(suite/"parameters.yaml", dict(layout=39, planned=4, max_steps=1500, seed=0, orders=orders,
          gpu=args.gpus, slots=[2,3], prior=.15, yaw_gate=False, assets=assets,
          layout_sha256=digest(Path(os.environ["ROBODOJO_ROOT"])/"Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_39.json"),
          sources={p.name:digest(p) for p in paths}, plan_sha256=digest(plan), fidelity_sha256=digest(args.fidelity),
          head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(pair,suite,i+1,args.gpus[i],i+2,o) for i,o in enumerate(orders)]
        write(suite/"summary.json", [row for future in futures for row in future.result()])

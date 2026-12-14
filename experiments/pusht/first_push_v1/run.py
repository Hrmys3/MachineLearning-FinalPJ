"""Freeze, then run one sequential pair from the repository root."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"act_prior_ablation_v1"))
from run_parallel import endpoints, idle_devices, ports_free
from run_pairs import CONTROL, HEAD, ROOT, digest, write


def now():
    return datetime.now(timezone.utc).isoformat()


def freeze_sources(suite, manifest):
    files=[manifest, HERE.parent/"act_prior_ablation_v1/run_pairs.py",
           HERE.parent/"act_prior_ablation_v1/run_parallel.py", *CONTROL.glob("*.py"),CONTROL/"run_development.sh", *HERE.glob("*.py"), HERE/"PLAN.md",
           ROOT/"scripts/pusht/checks/check_act_eval_link.py", ROOT/"scripts/pusht/tools/with_webrtc.sh",
           HERE.parent/"act_prior_ablation_v1/score_pairs.py", HERE.parent/"retract_yaw_v1/score.py"]
    hashes={}
    for p in files:
        key=str(p.relative_to(ROOT))
        dest=suite/"source"/key
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dest)
        hashes[key]=digest(dest)
    return hashes


def main():
    suite = ROOT/"outputs/pusht/eval/local_first_push_v1"
    gpu = sys.argv[1]
    slot = 2
    official = Path(os.environ["ROBODOJO_ROOT"]).resolve()
    layout = official/"Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_5.json"
    manifest = ROOT/"configs/pusht/diverse_diagnostic_inputs.json"
    binding = json.loads(manifest.read_text())
    assert digest(layout) == binding["layout_sha256"]["5"]
    assets = binding["artifacts"]
    assert all(digest(ROOT/k)==v for k,v in assets.items())
    assert gpu in dict(idle_devices()).values() and ports_free(endpoints(slot))
    suite.mkdir(parents=True, exist_ok=False)
    hashes = freeze_sources(suite, manifest)
    orders=[("off","0"),("push_only","0.15")]
    env=dict(os.environ,PUSHT_EVAL_STEPS="200",PUSHT_STREAM_SLOT=str(slot))
    write(suite/"parameters.yaml",dict(frozen_utc=now(),layout=5,layout_sha256=digest(layout),gpu=gpu,
          source_sha256=hashes, assets=assets,actions_cap=200, endpoint="after first completed retraction",
          order=orders,seed=0, reset_count=2,slot=slot,plan_sha256=digest(HERE/"PLAN.md"),
          env={k:env[k] for k in ("ROBODOJO_ROOT","POLICY_PYTHON","SIM_PYTHON","PUSHT_STREAM_HOST","PUSHT_EVAL_STEPS","PUSHT_STREAM_SLOT")},
          git_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    progress=[]
    for name,scale in orders:
        while gpu not in dict(idle_devices()).values() or not ports_free(endpoints(slot)):
            time.sleep(5)
        assert all(digest(ROOT/k)==v for k,v in hashes.items())
        cmd=["bash",str(CONTROL/"run_development.sh"),"5",str(HEAD),gpu,str(suite/name),
             "--first-push-probe","--act-prior-scale",scale]
        row=dict(name=name,started_utc=now(),cmd=cmd)
        progress.append(row)
        write(suite/"progress.json",progress)
        with (suite/(name+".log")).open("x") as log:
            code=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        row.update(finished_utc=now(),exit_code=code,verified=(suite/name/"verified.json").exists())
        write(suite/"progress.json",progress)
    subprocess.run([env["POLICY_PYTHON"],str(HERE/"score_local.py"),str(suite)],check=True)


if __name__=="__main__":
    main()

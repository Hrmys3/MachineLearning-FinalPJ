"""Run and score the registered new-reset layout-39 comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"act_prior_ablation_v1"))
from run_parallel import endpoints, idle_devices, ports_free, timestamp
from run_pairs import CONTROL, HEAD, ROOT, digest, write


def read(path):
    return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--gpu-uuid",required=True)
    args=parser.parse_args()
    os.chdir(ROOT)
    admission=ROOT/"outputs/pusht/checks/home_recovery_agreement_v1/summary.json"
    plan=HERE/"PROBE.md"
    admitted=read(admission)
    assert admitted["admit"] and digest(plan)==admitted["plan_sha256"]
    binding=read(ROOT/"configs/pusht/diverse_diagnostic_inputs.json")
    assets=binding["artifacts"]
    expected_layout=binding["layout_sha256"]["39"]
    layout=Path(os.environ["ROBODOJO_ROOT"])/"Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_39.json"
    assert digest(layout)==expected_layout and all(digest(ROOT/p)==h for p,h in assets.items())
    suite=args.output.resolve()
    suite.mkdir(parents=True,exist_ok=False)
    (suite/"source").mkdir()
    paths=[*CONTROL.glob("*.py"),CONTROL/"run_development.sh",plan,Path(__file__).resolve(),HERE/"admission.py",
           ROOT/"scripts/pusht/checks/check_act_eval_link.py",ROOT/"scripts/pusht/tools/with_webrtc.sh"]
    hashes={p:digest(p) for p in paths}
    for p in paths:
        shutil.copy2(p,suite/"source"/p.name)
    write(suite/"parameters.yaml",dict(layout=39,layout_sha256=digest(layout),assets=assets,
          sources={str(p.relative_to(ROOT)):v for p,v in hashes.items()},started=timestamp(),
          head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),gpu=args.gpu_uuid,
          order=["recovery","original"],prior=.15,retract_yaw_gate=False,max_steps=1500,admission_sha256=digest(admission)))
    jobs=[dict(name=n,status="queued") for n in ("recovery","original")]
    progress=suite/"progress.json"
    write(progress,jobs)
    initial={}
    for job in jobs:
        while args.gpu_uuid not in dict(idle_devices()).values() or not ports_free(endpoints(0)):
            time.sleep(10)
        assert all(digest(p)==h for p,h in hashes.items())
        run=suite/job["name"]
        cmd=["bash",str(CONTROL/"run_development.sh"),"39",str(HEAD),args.gpu_uuid,str(run),"--act-prior-scale","0.15"]
        if job["name"]=="recovery":
            cmd.append("--recover-home")
        job.update(status="running",start=timestamp())
        write(progress,jobs)
        with (suite/(job["name"]+".log")).open("x") as fp:
            code=subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT,
                                env=dict(os.environ,PUSHT_EVAL_STEPS="1500",PUSHT_STREAM_SLOT="0")).returncode
        job.update(returncode=code,end=timestamp())
        if code or not (run/"verified.json").exists():
            job["status"]="exception"
            write(progress,jobs)
            print(job,flush=True)
            continue
        v=read(run/"verified.json")
        server=read(run/"server/protocol.json")
        assert server.get("recover_home",False)==(job["name"]=="recovery")
        assert not server["retract_yaw_gate"] and server["act_prior_scale"]==.15
        assert v["layout_sha256"]==expected_layout and v["head_sha256"]==assets[str(HEAD)]
        client=read(run/"client/result.json")
        initial[job["name"]]=client["initial"]
        triggers=[]
        with (run/"server/action_events.jsonl").open() as log:
            for line,step in zip(log,client["steps"],strict=True):
                event=json.loads(line)
                assert event["request_index"]==step["action_index"]
                skill=event["components"]["push_skill"]
                signal=skill.get("home_recovery",{})
                if signal.get("triggered"):
                    assert skill["phase"]!="home"
                    triggers.append(dict(step=step["action_index"],arm=skill["arm"],phase=skill["phase"],
                                         template=skill["mode"],coverage=step["coverage"]["coverage"],signal=signal))
        job.update(status="verified",steps=v["steps"],native=v["native"],sustained=v["sustained"],
                   hold_step=v["first_sustained"],end_coverage=v["final_coverage"],triggers=triggers)
        print(job,flush=True)
        write(progress,jobs)
    write(suite/"summary.json",dict(jobs=jobs,identical_logged_initial=initial["original"]==initial["recovery"] if len(initial)==2 else None))


if __name__=="__main__":
    main()

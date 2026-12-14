"""Run the preregistered single-GPU sequence and keep outcomes separate from the frozen table."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CONTROL = HERE.parent/"fixed_layout92_act_v1"
PLAN_HASH = "c1e007b295052a147deb02aa7a3e0c13f3540d5f947b20ab8a695ef53477b920"
HEAD = Path("outputs/pusht/train/multilayout_diverse_v1/head.npz")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)


def schedule():
    plan = HERE/"FROZEN_PLAN.md"
    if digest(plan) != PLAN_HASH:
        raise ValueError("frozen table changed")
    rows = []
    for pair,layout,rep,first,a,second,b in re.findall(
        r"\| (P\d+) \| (\d+)／(\d+) \| (R\d+) (开|关) \| (R\d+) (开|关) \|",plan.read_text()
    ):
        for name,condition in ((first,a),(second,b)):
            rows.append(dict(pair=pair,layout=int(layout),rep=int(rep),run=name,on=condition=="开"))
    assert [r["run"] for r in rows]==[f"R{i:02}" for i in range(1,21)]
    assert all(rows[i]["on"] != rows[i+1]["on"] for i in range(0,20,2))
    return rows


def available(uuid):
    mem,util=subprocess.check_output(["nvidia-smi","-i",uuid,"--query-gpu=memory.used,utilization.gpu",
                                      "--format=csv,noheader,nounits"],text=True).strip().split(",")
    apps=subprocess.check_output(["nvidia-smi","-i",uuid,"--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
    return int(mem)<=64 and int(util)==0 and not apps


def pair_table(path,rows):
    with path.with_suffix(".tmp").open("w") as f:
        w=csv.writer(f)
        w.writerow(["pair","layout","repeat","on_sustained","off_sustained","category","on_status","off_status"])
        for a,b in zip(rows[::2],rows[1::2]):
            on,off=(a,b) if a["on"] else (b,a)
            x,y=on.get("sustained"),off.get("sustained")
            cls="pending" if x is None or y is None else {(True,True):"both",(False,False):"neither",
                                                           (True,False):"on_only",(False,True):"off_only"}[x,y]
            w.writerow([a["pair"],a["layout"],a["rep"],x,y,cls,on.get("status","pending"),off.get("status","pending")])
    path.with_suffix(".tmp").replace(path)


def check_result(run, row, returncode, expected_layout_hash, expected_head_hash):
    verified=run/"verified.json"
    if returncode==0 and verified.exists():
        v=json.loads(verified.read_text())
        server=json.loads((run/"server/protocol.json").read_text())
        assert server["act_prior_scale"] == (.15 if row["on"] else 0.) and not server["retract_yaw_gate"]
        assert v["layout_sha256"]==expected_layout_hash and v["head_sha256"]==expected_head_hash
        row.update(status="complete",sustained=v["sustained"],native=v["native"],terminal_coverage=v["final_coverage"])
    else:
        # Keep post-reset exceptions and positive hold evidence already flushed to disk.
        steps=run/"client/step_events.jsonl"
        if not steps.exists() or not steps.stat().st_size:
            row.update(status="infrastructure_or_reset_unverified",exit_code=returncode)
            return
        seen=False
        for line in steps.open():
            try:
                record=json.loads(line)
            except json.JSONDecodeError:
                continue
            seen |= record.get("completed",False) and record.get("coverage",{}).get("eligible_streak",0)>=10
        row.update(status="exception",exit_code=returncode,sustained=seen)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--gpu-uuid",required=True)
    parser.add_argument("--replay",type=Path,required=True)
    args=parser.parse_args()
    os.chdir(ROOT)
    rows=schedule()
    audit=json.loads((args.replay/"summary.json").read_text())
    assert audit["plan_sha256"]==PLAN_HASH and audit["implementation_sha256"]==digest(CONTROL/"push_skill_policy.py")
    assert set(audit["sources"])=={"0","3","5","6","9"}
    for src in audit["sources"].values():
        assert max(src["max_errors"].values())<=1e-6
    binding=json.loads(Path("configs/pusht/diverse_diagnostic_inputs.json").read_text())
    assets=binding["artifacts"]
    for name,expected in assets.items():
        if digest(Path(name))!=expected:
            raise ValueError(f"artifact mismatch: {name}")
    official=Path(os.environ["ROBODOJO_ROOT"])
    layouts={}
    for lid in sorted({r["layout"] for r in rows}):
        path=official/f"Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_{lid}.json"
        layouts[lid]=digest(path)
        assert layouts[lid] == binding["layout_sha256"][str(lid)]
        assert layouts[lid]==json.loads((Path(audit["sources"][str(lid)]["source"])/"verified.json").read_text())["layout_sha256"]
    args.output.mkdir(parents=True,exist_ok=False)
    src_dir=args.output/"source"
    src_dir.mkdir()
    files=[*CONTROL.glob("*.py"),CONTROL/"run_development.sh",HERE/"FROZEN_PLAN.md",Path(__file__).resolve()]
    for p in files:
        shutil.copy2(p,src_dir/p.name)
    binding=dict(plan_sha256=PLAN_HASH,gpu=args.gpu_uuid,layouts=layouts,artifacts=assets,schedule=rows,
                 source_sha256={str(p.relative_to(ROOT)):digest(p) for p in files},
                 git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                 replay_sha256=digest(args.replay/"summary.json"),max_actions=1500)
    write(args.output/"parameters.yaml",binding)
    env=dict(os.environ,PUSHT_EVAL_STEPS="1500")
    pair_table(args.output/"pairs.csv",rows)
    outcomes=args.output/"outcomes.json"
    for row in rows:
        while not available(args.gpu_uuid):
            time.sleep(30)
        for p in files:
            if digest(p)!=binding["source_sha256"][str(p.relative_to(ROOT))]:
                raise RuntimeError(f"source changed before {row['run']}: {p}")
        run=args.output/row["run"]
        print("START",row,flush=True)
        row["status"]="running"
        write(outcomes,rows)
        with (args.output/(row["run"]+".log")).open("x") as log:
            proc=subprocess.run(["bash",str(CONTROL/"run_development.sh"),str(row["layout"]),str(HEAD),
                                 args.gpu_uuid,str(run),"--act-prior-scale","0.15" if row["on"] else "0"],
                                env=env,stdout=log,stderr=subprocess.STDOUT)
        check_result(run,row,proc.returncode,layouts[row["layout"]],assets[str(HEAD)])
        write(outcomes,rows)
        pair_table(args.output/"pairs.csv",rows)
        if row["status"] == "infrastructure_or_reset_unverified":
            raise RuntimeError(f"{run} has no verified first step; inspect before proceeding")
        print("END",row,flush=True)


if __name__=="__main__":
    main()

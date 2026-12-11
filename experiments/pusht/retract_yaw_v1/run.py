"""Launch the three preregistered layout pairs on available GPUs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "act_prior_ablation_v1"))
from run_parallel import endpoints, idle_devices, load_json, ports_free, timestamp
from run_pairs import CONTROL, HEAD, ROOT, digest, write

ORDER = [(35, False), (36, True), (6, False)]


def pre_sim_gpu_error(run, launcher_log):
    # Only these pre-AppLauncher guards establish that the simulator never reset.
    log = run / "client.log"
    if not log.exists():
        return not run.exists() and "GPU occupied:" in launcher_log.read_text()
    server_result = run / "server/result.json"
    if not server_result.exists():
        return False
    server = load_json(server_result)
    if server["resets"] or server["action_requests"] or (run / "client/protocol.json").exists():
        return False
    message = log.read_text().splitlines()
    return bool(message) and message[-1] in {
        "RuntimeError: shared GPU must contain only this run policy process",
        "ValueError: selected GPU UUID mismatch or card not idle",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.chdir(ROOT)
    suite = args.output.resolve()
    binding = load_json(Path("configs/pusht/diverse_diagnostic_inputs.json"))
    assets = binding["artifacts"]
    for path, sha in assets.items():
        if digest(Path(path)) != sha:
            raise RuntimeError(f"asset hash mismatch: {path}")
    official = Path(os.environ["ROBODOJO_ROOT"])
    layouts = {}
    for layout, _ in ORDER:
        sha = digest(official / f"Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_{layout}.json")
        if sha != binding["layout_sha256"][str(layout)]:
            raise RuntimeError(f"layout mismatch: {layout}")
        layouts[layout] = sha
    suite.mkdir(parents=True, exist_ok=False)
    archive = suite/"source"
    archive.mkdir()
    files = [*CONTROL.glob("*.py"), CONTROL/"run_development.sh", HERE/"PLAN.md", Path(__file__),
             ROOT/"scripts/pusht/checks/check_act_eval_link.py", ROOT/"scripts/pusht/tools/with_webrtc.sh",
             HERE.parent/"act_prior_ablation_v1/run_parallel.py", HERE.parent/"act_prior_ablation_v1/run_pairs.py"]
    sources = {p: digest(p) for p in files}
    for p in files:
        shutil.copy2(p, archive / p.name)
    rows = [dict(layout=layout, gate=gate, status="queued", attempts=[]) for layout, first in ORDER for gate in (first, not first)]
    write(suite/"parameters.yaml", dict(plan_sha256=digest(HERE/"PLAN.md"), git=subprocess.check_output(
        ["git","rev-parse","HEAD"], text=True).strip(), source_sha256={str(p.relative_to(ROOT)):h for p,h in sources.items()},
        layouts=layouts, artifacts=assets, order=rows, act_prior_scale=.15, max_actions=1500, simulation_hz=25,
        policy_python=os.environ["POLICY_PYTHON"], sim_python=os.environ["SIM_PYTHON"], started=timestamp()))
    active = {}
    devices = {}
    delay = {}
    status_file = suite/"progress.json"
    def persist():
        write(status_file, rows)
    persist()
    while True:
        for layout, (proc, row) in list(active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            attempt = row["attempts"][-1]
            run = suite/attempt["dir"]
            attempt.update(end=timestamp(), returncode=rc)
            if rc == 0 and (run/"verified.json").exists():
                v = load_json(run/"verified.json")
                protocol = load_json(run/"server/protocol.json")
                assert protocol["act_prior_scale"] == .15 and protocol["retract_yaw_gate"] == row["gate"]
                assert v["layout_sha256"] == layouts[layout] and v["head_sha256"] == assets[str(HEAD)]
                assert load_json(run/"client/protocol.json")["gpu_uuid"] == devices[layout]
                row.update(status="verified", verified=attempt["dir"]+"/verified.json")
            elif pre_sim_gpu_error(run, suite/(attempt["dir"]+".log")) and len(row["attempts"]) < 3:
                row["status"] = "queued"
                delay[layout] = time.monotonic()+25
            else:
                row["status"] = "exception"
            print("END", layout, row["gate"], row["status"], flush=True)
            del active[layout]
            persist()
        if all(r["status"] in ("verified","exception") for r in rows):
            return
        for index, uuid in idle_devices():
            if any(devices[l]==uuid for l in active):
                continue
            for layout, _ in ORDER:
                if layout in active or time.monotonic() < delay.get(layout,0):
                    continue
                todo = next((r for r in rows if r["layout"]==layout and r["status"]=="queued"),None)
                if todo is None or devices.get(layout,uuid)!=uuid:
                    continue
                # Give a bound pair priority over a new pair on its own GPU.
                if any(devices.get(r["layout"])==uuid and r["layout"]!=layout and r["status"]=="queued" for r in rows):
                    continue
                slot = 0 if index==3 else index+2
                if not ports_free(endpoints(slot)):
                    continue
                for p,h in sources.items():
                    if digest(p)!=h:
                        raise RuntimeError(f"source changed: {p}")
                devices[layout]=uuid
                name=f"layout_{layout}_{'gate' if todo['gate'] else 'original'}_a{len(todo['attempts'])+1}"
                attempt=dict(dir=name, start=timestamp(), gpu=uuid, physical_index=index, ports=endpoints(slot))
                todo["attempts"].append(attempt)
                todo["status"]="running"
                cmd=["bash",str(CONTROL/"run_development.sh"),str(layout),str(HEAD),uuid,str(suite/name),
                     "--act-prior-scale","0.15"]
                if todo["gate"]:
                    cmd.append("--retract-yaw-gate")
                env=dict(os.environ,PUSHT_EVAL_STEPS="1500",PUSHT_STREAM_SLOT=str(slot))
                with (suite/(name+".log")).open("x") as log:
                    proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
                active[layout]=proc,todo
                persist()
                print("START",name,index,flush=True)
                break
        time.sleep(6)


if __name__=="__main__":
    main()

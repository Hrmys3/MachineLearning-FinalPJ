"""Continue an existing frozen suite, allocating each pair to one idle GPU."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

from run_pairs import CONTROL, HEAD, HERE, PLAN_HASH, ROOT, check_result, digest, pair_table, schedule, write


def load_json(path):
    return json.loads(path.read_text())


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def idle_devices():
    lines = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                                     "--format=csv,noheader,nounits"], text=True)
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                                         "--format=csv,noheader"], text=True).splitlines()
    idle = []
    for line in lines.splitlines():
        index, uuid, used, utilization = map(str.strip, line.split(","))
        if int(used) <= 64 and int(utilization) == 0 and uuid not in processes:
            idle.append((int(index), uuid))
    return idle


def endpoints(slot):
    media = 48024 + 24 * (slot - 2) if slot else 47998
    return dict(signal=49100 + slot, media=media, http=8011 + slot if slot else None)


def ports_free(ports):
    for key, port in ports.items():
        if port is None:
            continue
        kind = socket.SOCK_DGRAM if key == "media" else socket.SOCK_STREAM
        with socket.socket(type=kind) as sock:
            try:
                sock.bind(("", port))
            except OSError:
                return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--legacy-pid", required=True, type=int)
    args = parser.parse_args()
    os.chdir(ROOT)
    suite = args.suite.resolve()
    binding = load_json(suite / "parameters.yaml")
    rows = schedule()
    assert binding["plan_sha256"] == PLAN_HASH and binding["schedule"] == rows
    original_gpu = binding["gpu"]
    paths = {ROOT / path: expected for path, expected in binding["source_sha256"].items()
             if Path(path).name != "run_pairs.py"}
    assert digest(suite/"source/run_pairs.py") == binding["source_sha256"][str((HERE/"run_pairs.py").relative_to(ROOT))]
    paths.update({ROOT / p: h for p, h in binding["artifacts"].items()})
    official = Path(os.environ["ROBODOJO_ROOT"])
    for layout, expected in binding["layouts"].items():
        paths[official / f"Assets/Eval_Layout/RoboDojo/arx_x5/0/push_T_{layout}.json"] = expected
    for p, expected in paths.items():
        if digest(p) != expected:
            raise RuntimeError(f"frozen input changed: {p}")
    spool = suite/"parallel"
    spool.mkdir()
    sources = [Path(__file__).resolve(), HERE/"run_pairs.py", HERE/"PARALLEL_SCHEDULE.md",
               ROOT/"scripts/pusht/checks/check_act_eval_link.py", ROOT/"scripts/pusht/tools/with_webrtc.sh"]
    for path in sources:
        shutil.copy2(path, spool/path.name)
    changing = {p: digest(p) for p in sources}
    write(spool/"binding.json", dict(start=timestamp(), plan=PLAN_HASH, legacy_gpu=original_gpu,
                                     stages=[list(range(1,6)),list(range(6,11))],
                                     source_sha256={str(p.relative_to(ROOT)): h for p,h in changing.items()}))
    historical = load_json(suite/"outcomes.json")
    legacy_pairs = {r["pair"] for r in historical if r.get("status")}
    legacy_alive = True
    active = {}
    assignments = {p:original_gpu for p in legacy_pairs}
    def persist():
        write(spool/"outcomes.json", rows)
        pair_table(spool/"pairs.csv", rows)
        if not legacy_alive:
            write(suite/"outcomes.json", rows)
            pair_table(suite/"pairs.csv", rows)
    def sync_legacy():
        for prior, row in zip(load_json(suite/"outcomes.json"), rows, strict=True):
            if row["pair"] in legacy_pairs and prior.get("status"):
                row.update(prior, gpu=original_gpu, slot=0)
    sync_legacy()
    persist()
    while True:
        if legacy_alive:
            try:
                name = Path(f"/proc/{args.legacy_pid}/cmdline").read_bytes().split(b"\x00")
                alive = any(item.endswith(b"/run_pairs.py") for item in name)
            except FileNotFoundError:
                alive = False
            sync_legacy()
            if not alive:
                legacy_alive = False
                print("Serial worker handed over", timestamp(), flush=True)
                if any(r.get("status")=="running" for r in rows if r["pair"] in legacy_pairs):
                    raise RuntimeError("serial worker exited during a trial; inspect saved trial before continuation")
                persist()
        for name,(proc,row) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            check_result(suite/name, row, code, binding["layouts"][str(row["layout"])], binding["artifacts"][str(HEAD)])
            row["end"] = timestamp()
            if row["status"]=="complete":
                client=load_json(suite/name/"client/protocol.json")
                assert client["gpu_uuid"]==row["gpu"] and client["layout"]==row["layout"] and client["actions"]==1500
            print("END", name, row["status"], flush=True)
            del active[name]
            persist()
        terminal = {"complete","exception","infrastructure_or_reset_unverified"}
        if all(r.get("status") in terminal for r in rows):
            print("Schedule finished", timestamp(), flush=True)
            return
        wave = rows[:10] if any(r.get("status") not in terminal for r in rows[:10]) else rows[10:]
        reserved = {q["gpu"] for _,q in active.values()}
        if legacy_alive:
            reserved.add(original_gpu)
        for index, uuid in idle_devices():
            if uuid in reserved:
                continue
            waiting = [r for r in wave if r.get("status") not in terminal and r.get("status")!="running"]
            bound = [r for r in waiting if assignments.get(r["pair"])==uuid]
            pending = bound or [r for r in waiting if r["pair"] not in assignments]
            if not pending:
                continue
            row=pending[0]
            name=row["run"]
            slot=0 if uuid==original_gpu else index+2
            ports=endpoints(slot)
            if not ports_free(ports):
                continue
            for path, expected in {**changing, **{p:h for p,h in paths.items() if p.suffix in (".py",".md",".sh")}}.items():
                if digest(path)!=expected:
                    raise RuntimeError(f"source changed: {path}")
            if (suite/name).exists():
                raise RuntimeError(f"refusing to repeat existing trial {name}")
            env=dict(os.environ,PUSHT_EVAL_STEPS="1500",PUSHT_STREAM_SLOT=str(slot))
            assignments[row["pair"]]=uuid
            row.update(status="running",gpu=uuid,index=index,slot=slot,ports=ports,start=timestamp())
            with (suite/(name+".log")).open("x") as log:
                proc=subprocess.Popen(["bash",str(CONTROL/"run_development.sh"),str(row["layout"]),str(HEAD),
                                       uuid,str(suite/name),"--act-prior-scale","0.15" if row["on"] else "0"],
                                      env=env, stdout=log, stderr=subprocess.STDOUT)
            active[name]=proc,row
            reserved.add(uuid)
            print("START", name, row["pair"], "GPU",index, "ports",ports, flush=True)
            persist()
        time.sleep(8)


if __name__=="__main__":
    main()

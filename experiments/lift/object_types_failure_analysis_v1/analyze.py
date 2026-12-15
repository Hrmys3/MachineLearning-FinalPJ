"""Read-only, reproducible analysis of all any-lift failures and paired shape controls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from mlpj.lift.eval.analyze_phase_diagnostics import require_diagnostics, summarize_episode

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT/'outputs/lift/object_types_dev100_v1'
OUT = ROOT/'outputs/lift/object_types_failure_analysis_v1'
KINDS = ("box", "cylinder", "sphere")


def runs(mask):
    indices = np.flatnonzero(mask) + 1
    return [[int(a[0]), int(a[-1])] for a in np.split(indices, np.where(np.diff(indices)>1)[0]+1) if len(a)]


def analyze(ep, figures=None):
    d = summarize_episode(ep, figures)
    states = [json.loads(x) for x in (ep/'physical_states.jsonl').read_text().splitlines()]
    pred = [json.loads(x) for x in (ep/'predictions.jsonl').read_text().splitlines()]
    a = np.array([s['action'] for s in states]); after = [s['after'] for s in states]
    obj = np.array([s['cube_position'] for s in after]); eef = np.array([s['eef_position'] for s in after])
    gap = np.array([abs(s['gripper_qpos'][0]-s['gripper_qpos'][1]) for s in after])
    pads = np.array([[s['contacts'][k+'_fingerpad_cube'] for k in ('left','right')] for s in after])
    table = np.array([any(s['contacts'][k] for k in s['contacts'] if k.endswith('_table')) for s in after])
    result = json.loads((ep/'result.json').read_text())
    d.update(success_any=result['success_any'], positive_runs=runs(a[:,6]>0), upward_runs=runs(a[:,2]>0),
        pad_left_runs=runs(pads[:,0]), pad_right_runs=runs(pads[:,1]), both_pad_runs=runs(pads.all(1)),
        any_table_runs=runs(table), peak_z=float(obj[:,2].max()), peak_z_step=int(obj[:,2].argmax()+1),
        max_object_xy_shift_mm=float(np.linalg.norm(obj[:,:2]-np.array(states[0]['before']['cube_position'])[:2],axis=1).max()*1000),
        final_gap_mm=float(gap[-1]*1000), min_gap_mm=float(gap.min()*1000),
        snapshots=[dict(step=int(t), gripper=float(a[t-1,6]), az=float(a[t-1,2]), gap_mm=float(gap[t-1]*1000),
            eef_z=float(eef[t-1,2]), object_z=float(obj[t-1,2]),
            xy_distance_mm=float(np.linalg.norm(eef[t-1,:2]-obj[t-1,:2])*1000)) for t in (30,40,45,50,60,80,100)],
        closing_predictions=[dict(t=p['t'], first_offset=x['r_g'], selected_grip=[row[6] for row in p['clipped'][:2]]) for p,x in zip(pred,d['closing_offsets']) if 26<=p['t']<=60],
        source_sha256={f:hashlib.sha256((ep/f).read_bytes()).hexdigest() for f in ('result.json','steps.csv','physical_states.jsonl','predictions.jsonl')})
    return d


def sheet(ep, dest):
    # GIF durations, rather than frame indices, map control steps to video time.
    frames, times, elapsed = [], [], 0
    with Image.open(ep / "rollout.gif") as im:
        for i in range(im.n_frames):
            im.seek(i)
            times.append(elapsed)
            frames.append(im.convert("RGB"))
            elapsed += im.info.get("duration", 50)
    canvas=Image.new('RGB',(5*320,2*262),'white'); draw=ImageDraw.Draw(canvas)
    for j,step in enumerate((20,30,35,40,45,50,55,60,80,100)):
        idx=max(0,min(len(frames)-1,int(np.searchsorted(times,step*50,side='right')-1)))
        frame=frames[idx];frame.thumbnail((320,240)); x=j%5*320; y=j//5*262
        canvas.paste(frame,(x,y+22));draw.text((x+4,y+3),f'{ep.parent.name}/{ep.name} step~{step}',fill='black')
    canvas.save(dest)


def paired_episodes(source):
    """核对三类完整开发集，先验证失败轮次及其配对样本的输入。"""
    records = {}
    failed_ids = set()
    ids = list(range(100))
    for kind in KINDS:
        root = source / kind
        config = json.loads((root / "config.json").read_text())
        metrics = json.loads((root / "metrics.json").read_text())
        if (config["episode_ids"] != ids or metrics["n"] != len(ids)
                or metrics["completed"] != len(ids) or metrics["process_failures"]):
            raise ValueError(f"{kind} 需要完整评测编号 0–99 的结果")
        successes = 0
        for i in ids:
            ep = root / f"episode_{i:04d}"
            result = json.loads((ep / "result.json").read_text())
            if (result["episode_id"] != i or result["object_variant"]["kind"] != kind
                    or result["steps"] != 100 or type(result["success_any"]) is not bool):
                raise ValueError(f"轮次编号、物体、步数或成功标记不符 {ep}")
            success = result["success_any"]
            records[kind, i] = ep, success
            successes += success
            if not success:
                failed_ids.add(i)
        if successes != metrics["counts"]["success_any"]:
            raise ValueError(f"{kind} 逐轮结果与汇总不一致")
    pairs = []
    for (kind, i), (ep, success) in records.items():
        if i in failed_ids:
            require_diagnostics(ep)
            if not success and not (ep / "rollout.gif").is_file():
                raise FileNotFoundError(ep / "rollout.gif")
            pairs.append((kind, ep, success))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE, help="三类物体各 100 轮的评测根目录")
    parser.add_argument("--output", type=Path, default=OUT, help="新分析目录，拒绝覆盖")
    args = parser.parse_args()
    source = args.input.resolve()
    output = args.output
    if output.exists():
        parser.error(f"输出目录已存在 {output}")
    try:
        pairs = paired_episodes(source)
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"无法核对完整的配对结果 {error}")
    output.mkdir(parents=True, exist_ok=False)
    for kind in KINDS:
        (output / kind).mkdir()
    failures, controls = [], []
    for kind, ep, success in pairs:
        if success:
            controls.append(dict(analyze(ep), object_type=kind))
        else:
            failures.append(dict(analyze(ep, output / kind), object_type=kind))
            sheet(ep, output / kind / f"{ep.name}_frames.jpg")
    source_label = source.relative_to(ROOT) if source.is_relative_to(ROOT) else source
    payload=dict(source=str(source_label),failures=failures,paired_successes=controls,
        note='All any-lift failures; contacts at control boundaries only. Positive gripper means close; gap is joint separation proxy.')
    (output/'summary.json').write_text(json.dumps(payload,indent=2)+'\n')
    for d in failures+controls:
        print(d['object_type'],d['episode_id'],'OK' if d['success_any'] else 'FAIL', 'close',d['positive_runs'],'up',d['upward_runs'],'pads',d['pad_left_runs'],d['pad_right_runs'],'both',d['both_pad_runs'],'table',d['any_table_runs'],'xyshift',round(d['max_object_xy_shift_mm'],2),'min/finalgap',round(d['min_gap_mm'],2),round(d['final_gap_mm'],2),'future',d['blocks_closing_only_beyond_H'],'peak',round(d['peak_z'],6))

if __name__=='__main__':
    main()

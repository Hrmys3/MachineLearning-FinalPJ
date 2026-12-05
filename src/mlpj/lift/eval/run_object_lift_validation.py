"""方块/圆柱/球的零样本开发评测；每类独立模型XML、相同配对初态。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml
from mlpj.common.paths import PROJECT_ROOT
from mlpj.lift.config import load_config


def main():
    os.chdir(PROJECT_ROOT)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('outputs/lift/act_lift50_s42_h2_random100_v1/parameters.yaml'))
    p.add_argument('--sets',type=Path,default=Path('data/lift/object_dev100_v1'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',action='store_true',help='仅每类初态0；独立输出，不当作完整结果')
    args=p.parse_args();base=load_config(args.config)
    assert base['eval']['execution_horizon']==2 and base['eval']['steps']==100
    assert hashlib.sha256(Path(base['eval']['checkpoint']).read_bytes()).hexdigest()=='b990a45c2b664f6686e70af5e9ac80248f67b792fc05e589ae86f3f24b351fe8'
    args.output.mkdir(parents=True,exist_ok=False)
    kinds=['box','cylinder','sphere'];jobs=[]
    for kind in kinds:
        config=load_config(args.config)
        # The checkpoint pinned above was trained on 50 distinct PH episodes.
        config['train']['budget'] = 50
        config['random_set']['path']=str(args.sets/f'{kind}.hdf5')
        config['eval'].update(initial_states='random',policy='act_hold',phase_diagnostics=True,
                              episode_ids=[0] if args.smoke else None,episode_limit=None)
        config['performance']['torch_threads']=1
        # Identical setting for all types; 3 batches x2 workers <=6 total concurrent workers.
        path=args.output/f'{kind}.yaml';path.write_text(yaml.safe_dump(config,sort_keys=False))
        jobs.append((kind,path))
    (args.output/'protocol.json').write_text(json.dumps(dict(smoke=args.smoke,
        geometry_manifest_paths=[str(args.sets/f'{k}.json') for k in kinds],
        planned_per_type=1 if args.smoke else 100,maximum_global_workers=6,
        common_changes='torch_threads=1; phase_diagnostics=true; all other policy parameters from frozen H2',
        note='zero-shot development, one object/episode, no training; native center threshold retained, geometric metric supplemental'),indent=2))
    def launch(job):
        kind,config=job
        with (args.output/f'{kind}.log').open('w') as log:
            process=subprocess.run([sys.executable,'-u','scripts/lift/eval/run_act_validation.py',
                '--config',str(config),'--output',str(args.output/kind)],stdout=log,stderr=subprocess.STDOUT)
        return kind,process.returncode
    with ThreadPoolExecutor(max_workers=3) as pool:
        statuses=dict(pool.map(launch,jobs))
    summary={}
    for kind in kinds:
        path=args.output/kind/'metrics.json'
        summary[kind]=dict(returncode=statuses[kind],metrics=json.loads(path.read_text()) if path.exists() else None)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
    if any(statuses.values()):raise SystemExit(1)


if __name__=='__main__':main()

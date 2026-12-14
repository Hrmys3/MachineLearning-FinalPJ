"""由原random100建立3个配对primitive模型；不重采样、不覆盖源文件。"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import h5py
import mujoco
import numpy as np
from mlpj.common.paths import PROJECT_ROOT
from mlpj.lift.eval.lift_protocol import evaluation_ids
from mlpj.lift.object_variants import make_variant_xml,vertical_support


def main():
    import os
    os.chdir(PROJECT_ROOT)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('data/lift/lift_act/random_dev100_v1.hdf5'))
    p.add_argument('--output',type=Path,default=Path('data/lift/object_dev100_v1'))
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(f'{args.output} 已存在，请用 --output 选择新目录')
    manifest=json.loads(args.source.with_suffix('.json').read_text())
    settings={'random_set':dict(path=str(args.source),count=100,seed=manifest['seed']), 'eval':{}}
    evaluation_ids(argparse.Namespace(initial_states='random',settings=settings))
    with h5py.File(args.source) as f:
        if 'object_variant' in f.attrs:
            raise ValueError('配对初态须由原始 Lift 随机集生成')
        xml=f.attrs['model_xml'];attrs=dict(f.attrs);data={k:f[k][:] for k in f}
    # Equivalent asset path repair to robosuite.edit_model_xml, without simulation imports.
    package=Path(importlib.util.find_spec('robosuite').origin).parent
    root=ET.fromstring(xml)
    for elem in root.findall('./asset/mesh')+root.findall('./asset/texture'):
        name=elem.get('file')
        if name and '/robosuite/' in name:elem.set('file',str(package/name.rsplit('/robosuite/',1)[1]))
    compile_xml=ET.tostring(root,encoding='unicode')
    base=mujoco.MjModel.from_xml_string(compile_xml)
    body=mujoco.mj_name2id(base,mujoco.mjtObj.mjOBJ_BODY,'cube_main')
    geom=mujoco.mj_name2id(base,mujoco.mjtObj.mjOBJ_GEOM,'cube_g0')
    source_sha=hashlib.sha256(args.source.read_bytes()).hexdigest()
    args.output.mkdir(parents=True,exist_ok=False)
    for kind in ['box','cylinder','sphere']:
        newxml,spec=make_variant_xml(xml,kind,base.body_mass[body],base.geom_friction[geom])
        repaired,_=make_variant_xml(compile_xml,kind,base.body_mass[body],base.geom_friction[geom])
        model=mujoco.MjModel.from_xml_string(repaired);sim=mujoco.MjData(model)
        assert model.nq==base.nq and model.nv==base.nv and 1+model.nq+model.nv==data['states'].shape[1]
        bid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'cube_main');gid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'cube_g0')
        assert np.isclose(model.body_mass[bid],base.body_mass[body])
        assert np.array_equal(model.geom_friction[gid],base.geom_friction[geom])
        for state in data['states']:
            sim.time=state[0];sim.qpos[:]=state[1:1+model.nq];sim.qvel[:]=state[1+model.nq:]
            mujoco.mj_forward(model,sim)
            height=sim.xpos[bid,2];support=vertical_support(kind,spec['size'],sim.xmat[bid].reshape(3,3))
            assert height<.84 and 0<height-support-.8<.02
        path=args.output/f'{kind}.hdf5'
        with h5py.File(path,'x') as f:
            for k,v in attrs.items():f.attrs[k]=v
            f.attrs['model_xml']=newxml;f.attrs['object_variant']=json.dumps(spec)
            f.attrs['purpose']='zero-shot shape development; paired existing random100 poses'
            for k,v in data.items():f.create_dataset(k,data=v)
        manifest=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),count=100,
                      seed=int(attrs['generation_seed']),source_sha256=source_sha,object_variant=spec,
                      checks='100 compiled states initially unsuccessful and positive bottom clearance; matched mass/friction; shared robot and object states',
                      generator_source=Path(__file__).read_text())
        path.with_suffix('.json').write_text(json.dumps(manifest,indent=2))
        print(kind,spec,flush=True)


if __name__=='__main__':main()

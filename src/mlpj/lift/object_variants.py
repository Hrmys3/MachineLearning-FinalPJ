"""单自由体primitive替换与真实几何离桌度量；不改变旧Lift协议。"""
import xml.etree.ElementTree as ET
import numpy as np


def make_variant_xml(xml, kind, mass, friction):
    if kind not in ['box','cylinder','sphere']:
        raise ValueError('仅支持box/cylinder/sphere')
    root=ET.fromstring(xml)
    collision=root.find(".//geom[@name='cube_g0']")
    visual=root.find(".//geom[@name='cube_g0_vis']")
    if collision is None or visual is None:raise ValueError('缺少目标物体几何')
    half=np.fromstring(collision.get('size'),sep=' ')
    size=half.tolist() if kind=='box' else ([float(np.sqrt(half[0]*half[1])),float(half[2])] if kind=='cylinder' else [float(half[2])])
    spec=dict(kind=kind,size=size,mass=float(mass),friction=list(map(float,friction)),
              role='cube compatibility names; one object per episode',geometric_clearance_m=0.02)
    if kind=='box':return xml,spec
    for geom in [collision,visual]:
        geom.set('type',kind);geom.set('size',' '.join(map(str,size)))
    collision.set('mass',str(mass));collision.set('friction',' '.join(map(str,friction)))
    return ET.tostring(root,encoding='unicode'),spec


def vertical_support(kind,size,rotation):
    """primitive沿世界z轴的半支持高度，rotation为body到world旋转。"""
    row=np.asarray(rotation)[2]
    if kind=='box':return float(np.abs(row)@np.asarray(size))
    if kind=='sphere':return float(size[0])
    if kind=='cylinder':return float(size[0]*np.sqrt(max(0.,1-row[2]**2))+size[1]*abs(row[2]))
    raise ValueError(kind)


def clearance(env,spec):
    position=env.sim.data.body_xpos[env.cube_body_id]
    rotation=np.asarray(env.sim.data.body_xmat[env.cube_body_id]).reshape(3,3)
    return float(position[2]-vertical_support(spec['kind'],spec['size'],rotation)-env.model.mujoco_arena.table_offset[2])


def verify_variant(env,spec):
    """在恢复XML之后核验真实compiled几何，防止被旧模型覆盖。"""
    import mujoco
    gid=env.sim.model.geom_name2id('cube_g0')
    expected={'box':mujoco.mjtGeom.mjGEOM_BOX,'cylinder':mujoco.mjtGeom.mjGEOM_CYLINDER,'sphere':mujoco.mjtGeom.mjGEOM_SPHERE}[spec['kind']]
    if int(env.sim.model.geom_type[gid])!=int(expected):raise ValueError('恢复后物体类型与冻结spec不一致')
    size=np.asarray(env.sim.model.geom_size[gid])[:len(spec['size'])]
    mass=float(env.sim.model.body_mass[env.cube_body_id])
    friction=np.asarray(env.sim.model.geom_friction[gid])
    if not np.allclose(size,spec['size'],atol=1e-12,rtol=0) or not np.isclose(mass,spec['mass']):
        raise ValueError('恢复后物体尺寸/质量不一致')
    if not np.array_equal(friction,spec['friction']):raise ValueError('恢复后摩擦不一致')
    return dict(compiled_type=int(expected),size=size.tolist(),mass=mass,friction=friction.tolist())

"""双 X5 三维 Push-T。状态和动作接口与 RoboDojo 对齐，动力学为 MuJoCo 近似。"""
import copy
import json
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "data/pusht/robodojo_assets/1127bda94f17/Assets"
ROBOT = ASSETS / "Robots/x5"
CONFIG = ROOT / "configs/pusht/mujoco.yaml"
ARMS = np.r_[0:6, 8:14]
FINGERS = np.array([6, 7, 14, 15])
HOME = np.tile([0.] * 6 + [.044, .044], 2)
DT = .004
SUBSTEPS = 10


def _s(x):
    return " ".join(map(str, x))


def layout_poses(layout):
    if not isinstance(layout, (int, np.integer)) or not 0 <= layout < 10:
        raise ValueError("标定环境只开放开发布局 0–9")
    doc = json.loads((ASSETS / f"Eval_Layout/RoboDojo/arx_x5/0/push_T_{layout}.json").read_text())
    return tuple(np.array(obj["default_pos"] + obj["default_ori"], dtype=float)
                 for obj in (doc["Rigid"]["t"][0], doc["Geometry"]["t_cushion"][0]))


def native_target(action):
    """6+1+6+1，夹爪 0..1 转成两指同向的滑动关节目标（米）。"""
    u = np.asarray(action, dtype=float)
    if u.shape != (14,) or not np.isfinite(u).all():
        raise ValueError("需要有限的 14 维命令")
    v = u[[0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 13]]
    v[FINGERS] = np.clip(v[FINGERS], 0., 1.) * .054 - .010
    return v


@lru_cache(maxsize=1)
def _robot_source():
    files = {p.name: p.read_bytes() for p in (ROBOT / "meshes").glob("*.STL")}
    root = ET.parse(ROBOT / "X5A.urdf").getroot()
    for node in list(root):
        if "camera" in node.get("name", ""):
            root.remove(node)
    for link in root.findall("link"):
        for v in link.findall("visual"):
            link.remove(v)
        for col in link.findall("collision"):
            col.set("name", "col_" + link.get("name"))
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"), assets=files)
    spec.compile()
    return spec.to_xml(), files


def build_xml(settings, cameras=False):
    src, files = _robot_source()
    root = ET.fromstring(src)
    add = ET.SubElement
    add(root, "option", timestep=str(DT), integrator="implicitfast", iterations="30",
        cone=settings["cone"], impratio=str(settings["impratio"]))
    world = root.find("worldbody")
    arm = list(world)
    for node in arm:
        world.remove(node)
    drive = add(root, "actuator")
    # ARX.usd 零位记录的旋转，原始 .707 是截断值。
    for prefix, x in (("L", -.3), ("R", .3)):
        base = add(world, "body", name=prefix, pos=f"{x} -.45 .765",
                   quat="0.70699996 0 0 0.70721352")
        for node in arm:
            base.append(copy.deepcopy(node))
        for node in base.iter():
            if node is not base and node.get("name"):
                node.set("name", prefix + node.get("name"))
            if node.tag == "body":
                node.set("gravcomp", "1")
            elif node.tag == "geom":
                # 允许非相邻连杆自碰和双臂互碰。单个 STL 凸包近似原始碰撞体。
                node.attrib.update(contype="2", conaffinity="3", priority="1",
                                   solref=f'{settings["contact_time"]} 1',
                                   friction=f'{settings["tip_mu"]} .005 .0001')
                if node.get("mesh") == "base_link":
                    node.attrib.update(contype="0", conaffinity="0")
            elif node.tag == "joint":
                finger = node.get("type") == "slide"
                node.set("armature", "0" if finger else str(settings["armature"]))
                add(drive, "position", joint=node.get("name"),
                    kp=str(2300 if finger else 4400),
                    kv=str(settings["jaw_kv" if finger else "arm_kv"]))
    contact = dict(friction=f'{settings["table_mu"]} .005 .0001',
                   solref=f'{settings["contact_time"]} 1')
    add(world, "geom", type="box", name="table", size=".7 .55 .025", pos="0 -.05 .740",
        rgba=".78 .65 .48 1", **contact)
    obj = add(world, "body", name="T", pos="0 0 .7725")
    add(obj, "freejoint", name="object_free")
    # 两个互不重叠、等面积等质量的长方体，保留凹部。
    for part, x, sx, sy in (("bar", -.03, .01, .03), ("stem", .01, .03, .01)):
        add(obj, "geom", name="T_" + part, type="box", pos=f"{x} 0 0",
            size=f"{sx} {sy} .0075", mass=".175", rgba=".99 .12 .08 1", **contact)
    pad = add(world, "body", name="pad", pos="0 0 .765")
    for part, x, sx, sy in (("bar", -.032, .01, .034), ("stem", .01, .032, .01)):
        add(pad, "geom", name="pad_" + part, type="box", size=f"{sx} {sy} .00025",
            pos=f"{x} 0 .00025", contype="0", conaffinity="0", rgba=".46 .42 .42 1")
    if cameras:
        from .mj_cameras import add_cameras
        files = dict(files)
        add_cameras(root, world, files=files)
    return ET.tostring(root, encoding="unicode"), files


def _pose(value):
    p = np.asarray(value, float).copy()
    if p.shape != (7,) or not np.isfinite(p).all() or np.linalg.norm(p[3:]) < 1e-9:
        raise ValueError("无效位姿")
    p[3:] /= np.linalg.norm(p[3:])
    return p


class PushTEnv:
    """一次 step 接收一个绝对关节目标；每周期 40 ms。reset 之外不写回物体状态。"""

    def __init__(self, layout_id=5, cameras=False, settings=None):
        self.layout_id = layout_id
        self.initial = layout_poses(layout_id)
        self.settings = dict(settings or yaml.safe_load(CONFIG.read_text())["calibrated"])
        self.xml, files = build_xml(self.settings, cameras)
        self.model = mj.MjModel.from_xml_string(self.xml, assets=files)
        if (self.model.nq, self.model.nu) != (23, 16):
            raise RuntimeError("X5 关节数量异常")
        self.data = mj.MjData(self.model)
        self.t_geoms = {self.model.geom("T_" + key).id for key in ("bar", "stem")}
        self.arm_geoms = set(np.flatnonzero(self.model.geom_contype == 2))
        self.reset()

    def reset(self, q16=None, t_pose=None, pad_pose=None):
        m, d = self.model, self.data
        q = HOME if q16 is None else np.asarray(q16, float)
        if q.shape != (16,) or not np.isfinite(q).all():
            raise ValueError("需要有限的 16 维初始关节状态")
        self.pad = _pose(self.initial[1] if pad_pose is None else pad_pose)
        self.start = _pose(self.initial[0] if t_pose is None else t_pose)
        m.body("pad").pos[:] = self.pad[:3]
        m.body("pad").quat[:] = self.pad[3:]
        mj.mj_resetData(m, d)
        d.qpos[:16] = d.ctrl[:] = q
        d.qpos[16:] = self.start
        mj.mj_forward(m, d)
        self.index, self.first_contact = 0, None

    def step(self, action14, *, monitor=False):
        m, d = self.model, self.data
        goal = native_target(action14)
        q = d.qpos[:16].copy()
        q[7], q[15] = q[6], q[14]
        delta = (goal - q) / 9
        pos, vel = d.qpos, d.qvel
        for j in range(1, SUBSTEPS + 1):
            d.ctrl[:] = q + delta * min(j, 9)
            for k in (6, 14):
                cur = d.qpos[k]
                v = min(.044, max(-.010, d.ctrl[k]))
                d.ctrl[k] = d.ctrl[k+1] = min(cur + .0108, max(cur - .0108, v))
            mj.mj_step(m, d)
            # MuJoCo 软限位会让负目标下的手指穿透机械止挡。仅约束机器人的
            # 滑动关节行程和铰链速度，不对 T 块的位置、速度或接触冲量作修正。
            for k in (6, 7, 14, 15):
                if pos[k] < 0:
                    pos[k], vel[k] = 0., max(0., vel[k])
                elif pos[k] > .044:
                    pos[k], vel[k] = .044, min(0., vel[k])
            for k in (0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13):
                if abs(vel[k]) > 5.:
                    limited = 5. if vel[k] > 0 else -5.
                    pos[k] += DT * (limited - vel[k])
                    vel[k] = limited
            if monitor and self.first_contact is None:
                for a, b in d.contact.geom:
                    if ((a in self.arm_geoms and b in self.t_geoms) or
                            (b in self.arm_geoms and a in self.t_geoms)):
                        self.first_contact = (self.index+1, j)
                        break
        mj.mj_forward(m, d)
        self.index += 1
        if d.warning.number.sum() or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError(f"物理异常 step={self.index}")
        return d.qpos.copy()

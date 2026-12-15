"""基于同一批 100 个随机开发初态生成方块、圆柱和球的配对模型。"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np

from mlpj.common import paths
from mlpj.lift.eval.lift_protocol import evaluation_ids
from mlpj.lift.object_variants import make_variant_xml, vertical_support

COUNT = 100
KINDS = ("box", "cylinder", "sphere")


def load_source(source: Path) -> tuple[dict, dict[str, np.ndarray], str]:
    """沿用评测入口的清单、哈希、数量及种子校验，拒绝用变体再次派生。"""
    manifest = json.loads(source.with_suffix(".json").read_text())
    settings = {
        "random_set": {"path": str(source), "count": COUNT, "seed": manifest["seed"]},
        "eval": {},
    }
    evaluation_ids(argparse.Namespace(initial_states="random", settings=settings))
    with h5py.File(source, "r") as f:
        if "object_variant" in f.attrs:
            raise ValueError("配对初态须由原始 Lift 随机集生成")
        attrs = dict(f.attrs)
        data = {key: f[key][:] for key in f}
    return attrs, data, manifest["sha256"]


def local_asset_xml(xml: str) -> str:
    """仅为本机编译重定位网格与纹理，保存的模型仍沿用来源 XML 的路径。"""
    package = importlib.util.find_spec("robosuite")
    if package is None or package.origin is None:
        raise ModuleNotFoundError("无法定位 robosuite 的模型资产")
    root_dir = Path(package.origin).parent
    root = ET.fromstring(xml)
    for elem in root.findall("./asset/mesh") + root.findall("./asset/texture"):
        name = elem.get("file")
        if name and "/robosuite/" in name:
            elem.set("file", str(root_dir / name.rsplit("/robosuite/", 1)[1]))
    return ET.tostring(root, encoding="unicode")


def verify_states(base, model, states: np.ndarray, spec: dict) -> None:
    """逐条做前向运动学检查，不执行控制动作，也不重新采样。"""
    import mujoco

    kind = spec["kind"]
    if (model.nq, model.nv) != (base.nq, base.nv) or states.shape != (COUNT, 1 + model.nq + model.nv):
        raise ValueError(f"{kind} 的模型自由度或初态尺寸与原始模型不符")
    body_id = model.body("cube_main").id
    if not np.isclose(model.body_mass[body_id], base.body("cube_main").mass[0]):
        raise ValueError(f"{kind} 的质量与原始模型不符")
    if not np.array_equal(model.geom("cube_g0").friction, base.geom("cube_g0").friction):
        raise ValueError(f"{kind} 的摩擦参数与原始模型不符")

    sim = mujoco.MjData(model)
    for index, state in enumerate(states):
        sim.time = state[0]
        sim.qpos[:] = state[1:1 + model.nq]
        sim.qvel[:] = state[1 + model.nq:]
        mujoco.mj_forward(model, sim)
        height = sim.xpos[body_id, 2]
        rotation = sim.xmat[body_id].reshape(3, 3)
        support = vertical_support(kind, spec["size"], rotation)
        # 原场景桌面高 0.8 m。初态质心低于抬升阈值，物体底部离桌小于 2 cm。
        if not (height < 0.84 and 0 < height - support - 0.8 < 0.02):
            raise ValueError(f"{kind} 初态 {index} 的质心高度或离桌间隙不符合要求")


def save_variant(
    output: Path, attrs: dict, data: dict[str, np.ndarray], source_sha: str, xml: str, spec: dict,
) -> None:
    """原样复制每行状态及其种子，仅替换模型和变体说明。"""
    recorded_path = output / f"{spec['kind']}.hdf5"
    path = paths.PROJECT_ROOT / recorded_path
    with h5py.File(path, "x") as f:
        for key, value in attrs.items():
            f.attrs[key] = value
        f.attrs["model_xml"] = xml
        f.attrs["object_variant"] = json.dumps(spec)
        f.attrs["purpose"] = "zero-shot shape development; paired existing random100 poses"
        for key, values in data.items():
            f.create_dataset(key, data=values)

    manifest = {
        "path": str(recorded_path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "count": COUNT,
        "seed": int(attrs["generation_seed"]),
        "source_sha256": source_sha,
        "object_variant": spec,
        "checks": (
            "100 compiled states initially unsuccessful and positive bottom clearance; "
            "matched mass/friction; shared robot and object states"
        ),
        "generator_source": Path(__file__).read_text(),
    }
    with path.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/lift/lift_act/random_dev100_v1.hdf5"))
    parser.add_argument("--output", type=Path, default=Path("data/lift/object_dev100_v1"))
    args = parser.parse_args()
    output = paths.PROJECT_ROOT / args.output
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"{output} 已存在，请用 --output 选择新目录")

    attrs, data, source_sha = load_source(paths.PROJECT_ROOT / args.source)
    import mujoco

    xml = attrs["model_xml"]
    base = mujoco.MjModel.from_xml_string(local_asset_xml(xml))
    mass = base.body("cube_main").mass[0]
    friction = base.geom("cube_g0").friction

    output.mkdir(parents=True, exist_ok=False)
    for kind in KINDS:
        variant_xml, spec = make_variant_xml(xml, kind, mass, friction)
        model = mujoco.MjModel.from_xml_string(local_asset_xml(variant_xml))
        verify_states(base, model, data["states"], spec)
        save_variant(args.output, attrs, data, source_sha, variant_xml, spec)
        print(kind, spec, flush=True)


if __name__ == "__main__":
    main()

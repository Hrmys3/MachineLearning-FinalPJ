"""Generate two paired rigid-body Lift challenges. Material properties are simulation assumptions."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import h5py
import mujoco
import numpy as np

from mlpj.lift.eval.lift_protocol import evaluation_ids
from mlpj.lift.object_variants import verify_variant, vertical_support


def vector(values):
    return " ".join(map(str, values))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_model(root):
    package = Path(importlib.util.find_spec("robosuite").origin).parent
    for asset in root.findall("./asset/mesh") + root.findall("./asset/texture"):
        filename = asset.get("file", "")
        if "/robosuite/" in filename:
            asset.set("file", str(package / filename.rsplit("/robosuite/", 1)[1]))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def prepare(destination, name, kind, size, density, sliding, rgba, specular, shininess):
    source = Path(f"data/lift/object_dev100_v1/{kind}.hdf5")
    template = json.loads(source.with_suffix(".json").read_text())
    if sha256(source) != template["sha256"]:
        raise ValueError("Unexpected source digest")
    with h5py.File(source) as f:
        attrs = dict(f.attrs)
        data = {key: f[key][:] for key in f}
    original = json.loads(attrs["object_variant"])
    root = ET.fromstring(attrs["model_xml"])
    radius = size[0]
    if kind == "cylinder":
        height = 2 * size[1]
        mass = density * math.pi * radius**2 * height
        transverse = mass * (3 * radius**2 + height**2) / 12
        inertia = [transverse, transverse, mass * radius**2 / 2]
    else:
        mass = density * 4 * math.pi * radius**3 / 3
        inertia = [0.4 * mass * radius**2] * 3
    friction = [sliding, 0.005, 0.0001]
    spec = dict(original, size=size, mass=mass, friction=friction, density_kg_m3=density,
                material=name, collision_priority=1, rgba=rgba, specular=specular, shininess=shininess,
                inertia_kg_m2=inertia, material_model="Rigid body, illustrative parameters")
    ET.SubElement(root.find("asset"), "material", name=name, rgba=vector(rgba),
                  specular=str(specular), shininess=str(shininess))
    collision = root.find(".//geom[@name='cube_g0']")
    visual = root.find(".//geom[@name='cube_g0_vis']")
    collision.attrib.update(priority="1", size=vector(size), mass=str(mass), friction=vector(friction), rgba=vector(rgba))
    visual.attrib.update(size=vector(size), material=name)
    attrs["model_xml"] = ET.tostring(root, encoding="unicode")
    attrs["object_variant"] = json.dumps(spec)
    attrs["purpose"] = "GPT-Direct paired challenge, size and material changed together"
    model = compile_model(root)
    body = model.body("cube_main")
    geom = model.geom("cube_g0_vis")
    mat = model.material(name)
    np.testing.assert_equal(int(model.geom("cube_g0").priority[0]), 1)
    np.testing.assert_allclose(body.inertia, inertia, rtol=1e-10)
    np.testing.assert_allclose(geom.size[:len(size)], size)
    np.testing.assert_equal(int(geom.matid[0]), mat.id)
    np.testing.assert_equal(geom.type, model.geom("cube_g0").type)
    np.testing.assert_allclose(mat.rgba, rgba)
    np.testing.assert_allclose(mat.specular, specular)
    np.testing.assert_allclose(mat.shininess, shininess)
    # Adapt the native MuJoCo name lookup to robosuite's model interface.
    wrapped = SimpleNamespace(geom_name2id=lambda key: model.geom(key).id, geom_type=model.geom_type,
                              geom_size=model.geom_size, body_mass=model.body_mass,
                              geom_friction=model.geom_friction)
    verify_variant(SimpleNamespace(sim=SimpleNamespace(model=wrapped), cube_body_id=body.id), spec)
    sim = mujoco.MjData(model)
    z_index = 1 + int(model.joint("cube_joint0").qposadr[0]) + 2
    if data["states"].shape != (100, 1 + model.nq + model.nv):
        raise ValueError("Unexpected state topology")
    for i, state in enumerate(data["states"]):
        sim.time = state[0]
        sim.qpos[:] = state[1:1 + model.nq]
        sim.qvel[:] = state[1 + model.nq:]
        mujoco.mj_forward(model, sim)
        rotation = sim.xmat[body.id].reshape(3, 3)
        before = vertical_support(kind, original["size"], rotation)
        after = vertical_support(kind, size, rotation)
        initial_bottom = sim.xpos[body.id, 2] - before
        state[z_index] += after - before
        data["cube_positions"][i, 2] += after - before
        sim.qpos[:] = state[1:1 + model.nq]
        mujoco.mj_forward(model, sim)
        np.testing.assert_allclose(sim.xpos[body.id], data["cube_positions"][i], atol=1e-10, rtol=0)
        z = sim.xpos[body.id, 2]
        if not (z < .84 and 0 < z - after - .8 < .02 and abs(z - after - initial_bottom) < 1e-10):
            raise ValueError("Unexpected initial clearance")
    path = destination / f"{name}.hdf5"
    with h5py.File(path, "x") as f:
        f.attrs.update(attrs)
        for key, values in data.items():
            f.create_dataset(key, data=values)
    seed = int(attrs["generation_seed"])
    manifest = dict(path=str(path), sha256=sha256(path), seed=seed, count=len(data["states"]),
                    source=str(source), source_sha256=template["sha256"], object_variant=spec,
                    generator_sha256=sha256(Path(__file__)),
                    checks="Compiled mass, inertia, geometry, material and friction; same initial bottom; paired states")
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    settings = {"random_set": {"path": str(path), "seed": seed, "count": 100}, "eval": {}}
    ids = evaluation_ids(SimpleNamespace(initial_states="random", settings=settings))
    if ids != list(range(100)):
        raise ValueError("Incomplete evaluation set")
    print(name, "verified", len(ids), "states", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/lift/gpt_shape_v1"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    prepare(args.output, "metal_cylinder", "cylinder", [0.016, 0.018], 2700, 0.55,
            [0.56, 0.62, 0.69, 1.0], 0.9, 0.7)
    prepare(args.output, "rubber_sphere", "sphere", [0.025], 1050, 1.3,
            [0.04, 0.24, 0.82, 1.0], 0.05, 0.08)


if __name__ == "__main__":
    main()

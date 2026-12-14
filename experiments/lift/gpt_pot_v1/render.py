"""Draw observation frames and fill the gaps from the unmodified state log."""
import argparse
import json
from pathlib import Path

import mujoco as mj
from PIL import Image

from scene import VIEWS


class Camera:
    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.options = mj.MjvOption()
        self.options.geomgroup[0] = 0
        self.options.sitegroup[:] = 0
        self.renderer = mj.Renderer(model, 320, 320)

    def frame(self, state):
        m, d = self.model, self.data
        d.time = state[0]
        d.qpos[:] = state[1:m.nq + 1]
        d.qvel[:] = state[m.nq + 1:]
        mj.mj_forward(m, d)
        frame = Image.new("RGB", (640, 640))
        for i, camera in enumerate(VIEWS):
            self.renderer.update_scene(d, camera=camera, scene_option=self.options)
            frame.paste(Image.fromarray(self.renderer.render()), (i % 2 * 320, i // 2 * 320))
        return frame

    def close(self):
        self.renderer.close()


def fill(root):
    camera = Camera(mj.MjModel.from_binary_path(str(root / "model.mjb")))
    try:
        for entry in map(json.loads, (root / "states.jsonl").read_text().splitlines()):
            output = root / "frames" / f"{entry['step']:04d}.png"
            if not output.exists():
                camera.frame(entry["sim_state"]).save(output, compress_level=1)
    finally:
        camera.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    fill(parser.parse_args().episode)

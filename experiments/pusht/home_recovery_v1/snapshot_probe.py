"""Warm the real policy with reference observations and restore the scene at action 95."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch


class SnapshotProbe:
    last_action = 127

    def __init__(self, role, run):
        self.role = role
        self.root = run.parent / "reference"
        if role != run.name or role not in {"reference", "restore1", "restore2"}:
            raise ValueError("use a dedicated suite with reference/restore1/restore2 directories")
        self.archive = self.root / "client/scene_0095.pt"
        if role != "reference":
            self.history = json.loads((self.root / "client/result.json").read_text())["steps"]

    def observation(self, env, i, obs):
        if i <= 95 and self.role != "reference":
            row = self.history[i-1]
            obs["state"] = {k: np.asarray(v) for k,v in row["sent_state"].items()}
            filename = "received_observation.npz" if i == 1 else f"received_observation_{i:04d}.npz"
            with np.load(self.root / "server" / filename) as images:
                for k in images:
                    assert hashlib.sha256(images[k].tobytes()).hexdigest() == row["sent_cameras"][k]["sha256"]
                    obs["vision"][k]["color"] = images[k]
        if i != 96:
            return obs
        scene = env.sim.scene
        layout = env.scene_manager.layout_manager
        block = layout.get_scene_object(0, layout.get_instance_name(0, "t"))
        names = ("joint_pos_target", "joint_vel_target", "joint_effort_target")
        if self.role == "reference":
            state = scene.get_state()
            drives = {k: [getattr(a.data,n).clone() for n in names] for k,a in scene.articulations.items()}
            assert drives and block is not None
            position, orientation = block.get_world_pose()
            values = (position, orientation, block.get_linear_velocity(), block.get_angular_velocity())
            rigid = [torch.as_tensor(v).clone() for v in values]
            torch.save(dict(state=state, drives=drives, block=rigid), self.archive)
            return obs
        saved = torch.load(self.archive, weights_only=True)
        scene.reset_to(saved["state"])
        for k,(pos,vel,effort) in saved["drives"].items():
            robot = scene.articulations[k]
            robot.set_joint_position_target(pos)
            robot.set_joint_velocity_target(vel)
            robot.set_joint_effort_target(effort)
        position, orientation, linear, angular = saved["block"]
        block.set_world_pose(position=position, orientation=orientation)
        block.set_linear_velocity(linear)
        block.set_angular_velocity(angular)
        scene.write_data_to_sim()
        return env.get_obs()

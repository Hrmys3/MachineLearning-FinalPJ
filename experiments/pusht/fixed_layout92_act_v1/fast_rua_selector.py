"""Select an existing diverse stroke using deployment-time observations."""
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image


class FastRuaSelector:
    def __init__(self, python, weights, directory):
        self.command = [python, str(Path(__file__).with_name("fast_rua_infer.py")), str(weights)]
        self.directory = directory
        directory.mkdir()

    def choose(self, policy, lengths):
        folder = self.directory / f"stroke_{policy.strokes:04d}_t{policy.t:04d}"
        folder.mkdir()
        for name, array in policy.images.items():
            Image.fromarray(array).save(folder / (name + ".png"))
        yaw = policy.block[2]
        rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        delta = rot.T @ (policy.pad[:2] - policy.block[:2])
        yaw_error = (policy.pad[2] - yaw + math.pi) % (2 * math.pi) - math.pi
        joints = [float(v) for side in ("left", "right") for part in ("arm", "ee")
                  for v in np.ravel(policy.state[f"{side}_{part}_joint_state"])]
        rows = []
        for i, (row, length) in enumerate(zip(policy.model["push_bank"], lengths)):
            rows.append([i, *(np.round(row[:2]*1000, 1).tolist()), *np.round(row[2:4], 2),
                         round(length*1000, 1), *np.round(row[8:10]*length*1000, 1),
                         round(math.degrees(row[10]*length), 1),
                         max(0, policy.cooldown.get(i, 0)-policy.strokes)])
        prompt = (
            "Push the T-shaped block to align precisely with the gray T-shaped pad. Select one stroke. "
            "All XY quantities below are in the current block frame, millimeters. "
            "Positive yaw is CCW looking down. The last three signed motion quantities in each row "
            "are demonstration-based estimates of the resulting block displacement and rotation. "
            "Use the views, translation and yaw needs together. Cooldown>0 denotes a recently ineffective stroke. "
            f"Desired block change [dx_mm,dy_mm,dyaw_deg]={np.round([* (delta*1000), math.degrees(yaw_error)],1).tolist()}. "
            f"Current joints (left 6+gripper, right 6+gripper)={np.round(joints,3).tolist()}. "
            "Rows are [id,contact_x,contact_y,push_dir_x,push_dir_y,length_mm,estimated_dx,estimated_dy,"
            "estimated_dyaw_deg,cooldown].\n" + "\n".join(json.dumps(r) for r in rows) +
            '\nReturn only JSON with integer template_id and rotation ("CW", "CCW", or "STILL") '
            "predicting the signed rotation produced by your chosen stroke."
        )
        (folder/"prompt.txt").write_text(prompt)
        for attempt in (1, 2):
            start = time.monotonic()
            record = {}
            try:
                proc = subprocess.run([*self.command, str(folder)], capture_output=True, text=True, timeout=150)
                record.update(stdout=proc.stdout, stderr=proc.stderr, returncode=proc.returncode)
                proc.check_returncode()
                result = json.loads(proc.stdout.strip().splitlines()[-1])
                answer = result["answer"].strip()
                if answer.startswith("```json") and answer.endswith("```"):
                    answer = answer[7:-3].strip()
                choice = json.loads(answer)
                idx = choice["template_id"]
                if type(idx) is not int or not 0 <= idx < len(rows) or choice["rotation"] not in ("CW","CCW","STILL"):
                    raise ValueError("invalid template or rotation")
                record.update(choice=choice, inference=result)
                return idx
            except (ValueError, KeyError, IndexError, subprocess.SubprocessError) as exc:
                record["error"] = str(exc)
                if attempt == 2:
                    raise RuntimeError(f"Fast-RUA interface failed: {folder}") from exc
            finally:
                record["seconds"] = time.monotonic()-start
                (folder/f"attempt_{attempt}.json").write_text(json.dumps(record, indent=2))

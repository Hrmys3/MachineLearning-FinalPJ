"""Offline right-wrist frustum and RGB audit at fixed home-phase checks."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from compare_views import ROOT, TablePose, cv2, read
from table_pose import wrist_frame
from train_push_skills import calibration
from visual_retarget import OUTLINE


KEY = "cam_right_wrist"
CASES = {
    36: ("outputs/pusht/eval/retract_yaw_v1/layout_36_gate_a1", 513, 246),
    39: ("outputs/pusht/checks/diverse_1500_v1/layout_39", 674, 206),
}


def projected_mask(shape, k, camera, block):
    # Inverse projection at integer pixel centres, including near-plane clipping.
    # The two disjoint-interior rectangles give the visual mesh's T-shaped top.
    local_from_camera = np.linalg.inv(wrist_frame(block)) @ camera
    y, x = np.indices(shape)
    pixels = np.stack([x, y, np.ones_like(x)], axis=-1)
    axes = np.diag([1, -1, -1])
    rays = pixels @ np.linalg.inv(k).T @ axes @ local_from_camera[:3, :3].T
    origin = local_from_camera[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = (.0075 - origin[2]) / rays[:, :, 2]
        xy = origin[:2] + depth[:, :, None] * rays[:, :, :2]
    lx, ly = xy.transpose(2, 0, 1)
    inside = ((lx >= -.04) & (lx <= -.02) & (abs(ly) <= .03)) | (
        (lx >= -.02) & (lx <= .04) & (abs(ly) <= .01))
    top = np.column_stack([OUTLINE, np.full(len(OUTLINE), .0075)])
    camera_points = (top - origin) @ local_from_camera[:3, :3] @ axes
    return inside & (depth > 0), camera_points


def main():
    cv2.setNumThreads(1)
    out = ROOT / "outputs/pusht/checks/home_recovery_wrist_projection_v1"
    head = ROOT / "outputs/pusht/train/multilayout_diverse_v1/head.npz"
    head_hash = hashlib.sha256(head.read_bytes()).hexdigest()
    with np.load(head) as archive:
        model = dict(archive)
    k, mount = model["cam_k"][2], model["wrist_cal"][1]
    demo = ROOT / "data/pusht/robodojo_demos/1127bda94f17/data/RoboDojo/push_T/arx_x5/data/episode_0000000.hdf5"
    with h5py.File(demo) as f:
        recorded = calibration(f)
        np.testing.assert_allclose(k, recorded["cam_k"][2], rtol=0, atol=1e-9)
        np.testing.assert_allclose(mount, recorded["wrist_cal"][1], rtol=0, atol=1e-9)
        demo_shape = tuple(f[f"vision/{KEY}/shape"][:])
        extrinsic_errors = [float(np.max(np.abs(wrist_frame(p) @ mount - e))) for p, e in
                            zip(f["state/right_ee_poses"][:], f[f"vision/{KEY}/extrinsic_matrix"][:], strict=True)]
    detector = TablePose(model)
    report = dict(head_sha256=head_hash, intrinsic=k.tolist(), wrist_from_camera=mount.tolist(),
                  demo_extrinsic_max_abs_error=max(extrinsic_errors), rows=[])
    out.mkdir(exist_ok=False)
    for layout, (path, entry, count) in CASES.items():
        base = ROOT / path
        assert read(base/"verified.json")["head_sha256"] == head_hash
        steps = read(base/"client/result.json")["steps"]
        with (base/"server/action_events.jsonl").open() as f:
            events = [json.loads(line) for line in f]
        checks = [i for i in range(entry + 1, len(steps) + 1)
                  if events[i-2]["components"]["push_skill"]["phase"] == "home" and (i-1) % 4 == 0]
        assert len(checks) == count
        for label, i in [("first", checks[0]), ("middle", checks[(count-1)//2]), ("last", checks[-1])] + (
                [("positive", 685)] if layout == 39 else []):
            row = steps[i-1]
            assert row["action_index"] == events[i-1]["request_index"] == events[i-1]["model_t_before"] + 1 == i
            meta = row["sent_cameras"][KEY]
            with np.load(base/"server"/f"received_observation_{i:04d}.npz") as a:
                rgb = a[KEY]
            assert rgb.shape == tuple(meta["shape"]) == demo_shape and rgb.dtype == np.uint8
            assert hashlib.sha256(rgb.tobytes()).hexdigest() == meta["sha256"]
            wrists = [row["sent_state"][side+"_ee_pose"] for side in ("left", "right")]
            block = row["before"]["objects"]["t"]
            camera = wrist_frame(wrists[1]) @ mount
            mask, vertices = projected_mask(rgb.shape[:2], k, camera, block)
            r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
            red = (r > 185) & (r-g > 65) & (r-b > 32)
            prior = np.array(events[i-2]["components"]["push_skill"]["block"])
            _, score = detector.detect({KEY: rgb}, wrists, "block", prior)
            overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (255,255,0), 1)
            assert cv2.imwrite(str(out/f"layout_{layout}_{i}.png"), overlay)
            uv = vertices @ k.T
            front = vertices[:, 2] > 0
            report["rows"].append(dict(layout=layout, path=path, step=i, selection=label, wrist=wrists[1],
                world_from_camera=camera.tolist(), block=block, image_shape=list(rgb.shape), image_sha256=meta["sha256"],
                depth_range_m=[float(vertices[:, 2].min()), float(vertices[:, 2].max())],
                front_vertices_uv=(uv[front, :2]/uv[front, 2:]).tolist(),
                projected_px=int(mask.sum()), red_in_projection=int((mask & red).sum()), red_in_image=int(red.sum()),
                wrist_score=float(score)))
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    for row in report["rows"]:
        print(*(row[key] for key in ("layout","step","projected_px","red_in_projection","red_in_image","wrist_score","depth_range_m")))


if __name__ == "__main__":
    main()

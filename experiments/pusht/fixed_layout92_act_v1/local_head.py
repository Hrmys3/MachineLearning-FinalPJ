"""Observation-conditioned local action head for the three executed ACT slots."""
import cv2
import numpy as np

CAMERAS = ('cam_head', 'cam_left_wrist')


def vision(images):
    # Soft spatial occupancy of the red block preserves location even under partial occlusion.
    grids = []
    for name in CAMERAS:
        img = images[name].astype(np.int16)
        mask = (img[..., 0] > 190) & (img[..., 0]-img[..., 1] > 70) & (img[..., 0]-img[..., 2] > 35)
        grids.append(np.sqrt(cv2.resize(mask.astype(np.float32), (8, 6), interpolation=cv2.INTER_AREA)).ravel())
    return np.concatenate(grids)


def features(q, chunk, visual):
    return np.concatenate((q[:7]/.25, chunk[0, :7]/.50, visual*1.5))


def basis(x, centers, bandwidth):
    distance = np.sum((centers-x)**2, axis=1)
    w = np.exp(-(distance-distance.min()) / (2*bandwidth**2))
    return w / w.sum()


def terminal_xy(model, offset):
    x = np.r_[1., (offset[:2]-model['terminal_center'])/.005]
    xy = x @ model['terminal_coef']
    if 'depth_steps' in model:
        xy[1] = offset[3]
    return np.clip(xy, -.006, .006)


def predict(model, q, chunk, visual, step, offset=None):
    x = features(q, chunk, visual)
    if model['phase_scale'] > 0:
        x = np.append(x, min(step, int(model['last_step']))/model['phase_scale'])
    w = basis(x, model['centers'], model['bandwidth'])
    delta = np.einsum('n,nkd->kd', w, model['weights'])
    target = model.get('state_anchor', 1.0)*q + delta
    if 'retarget_weights' in model:
        target[:, :6] += np.einsum('n,nkdp,p->kd', w, model['retarget_weights'], offset[:3])
    if 'terminal_maps' in model:
        indices = np.minimum(step + np.arange(len(target)), len(model['terminal_maps'])-1)
        target[:, :6] += model['terminal_maps'][indices] @ terminal_xy(model, offset)
    return target.astype(np.float32), int(w.argmax())

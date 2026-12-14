"""Fit an RBF action readout on frozen fixed92 ACT predictions using CPU ridge regression."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
from local_head import CAMERAS, basis, features, vision

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--phase-scale', type=float, default=0, help='optional elapsed actions per feature unit')
parser.add_argument('--state-anchor', type=float, default=1.0,
                    help='fraction of measured joint state added to the learned target')
args = parser.parse_args()
if not 0 <= args.state_anchor <= 1 or args.phase_scale < 0:
    parser.error('state anchor must be in [0,1] and phase scale nonnegative')
root = Path.cwd()
up = Path('/home/catlab/ml-ws/MachineLearning-FinalPJ/third_party/pusht/RoboDojo')
sys.path.insert(0, str(up))
from XPolicyLab.utils.process_data import decode_image_bit

base = root/'outputs/pusht/checks/fixed92_fusion_offline_v1'
demo = root/'data/pusht/fixed_layout92_expert_v1/episode_0000000.hdf5'
ref = json.loads((base/'report.json').read_text())
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
assert digest(demo)==ref['demo_sha256']
args.output.mkdir(parents=True, exist_ok=False)
with np.load(base/'predictions.npz') as cache:
    q, target = cache['state'], cache['target']
    chunk = .75*cache['absolute'][:,:3]+.25*cache['residual'][:,:3]
with h5py.File(demo) as f:
    x = np.stack([features(q[i], chunk[i], vision({cam:decode_image_bit(f[f'vision/{cam}/colors'][i])
                                                  for cam in CAMERAS})) for i in range(len(q))])
if args.phase_scale:
    x = np.column_stack((x, np.arange(len(q))/args.phase_scale))
centers = x[::2].copy()
bandwidth = .12
design = np.stack([basis(row, centers, bandwidth) for row in x])
weights = []
errors = []
for k in range(3):
    n = len(q)-k
    X = design[:n]
    y = target[k:]-args.state_anchor*q[:n]
    coef = np.linalg.solve(X.T@X + .002*np.eye(len(centers)), X.T@y)
    weights.append(coef)
    errors.append(float(np.abs((X@coef-y)[:,:6]).mean()))
path = args.output/'head.npz'
np.savez(path, centers=centers, weights=np.stack(weights, axis=1), bandwidth=bandwidth,
         phase_scale=args.phase_scale, state_anchor=args.state_anchor, last_step=len(q)-1)
report = dict(models=ref['models'], demo_sha256=ref['demo_sha256'], head_sha256=digest(path),
              predictions_sha256=digest(base/'predictions.npz'), train_left_mae=errors,
              initial_error_rad=float(np.abs(design[0]@weights[0]+args.state_anchor*q[0]-target[0])[:6].max()),
              state_anchor=args.state_anchor, centers=len(centers), slots=3, ridge=.002, bandwidth=bandwidth, phase_scale=args.phase_scale,
              git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              source={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('local_head.py')]})
(args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

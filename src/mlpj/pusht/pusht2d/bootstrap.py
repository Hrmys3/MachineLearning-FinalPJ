"""Reserve visibility of an idle GPU before importing torch (not a GPU lock)."""
import os
import subprocess
from pathlib import Path


def prepare(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    free = [r.split(',') for r in rows.splitlines()
            if int(r.split(',')[2]) <= 9 and int(r.split(',')[3]) == 0]
    if not free:
        raise RuntimeError('No idle GPU; refusing to start')
    os.environ.update(CUDA_VISIBLE_DEVICES=free[0][1].strip(), SDL_VIDEODRIVER='dummy',
        SDL_AUDIODRIVER='dummy', HF_HUB_OFFLINE='1', WANDB_MODE='disabled',
        CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='2')
    output.mkdir(parents=True, exist_ok=False)
    (output/'gpu-before.csv').write_text(rows)
    return output

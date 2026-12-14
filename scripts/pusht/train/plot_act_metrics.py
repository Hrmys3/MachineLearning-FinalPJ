"""从已有Push-T训练日志补画或重画指标曲线，不启动训练/GPU。"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from mlpj.pusht.plot_training import plot_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    metrics = args.run_dir / "metrics.jsonl"
    output = args.run_dir / "training_curves.png"
    print(plot_metrics(metrics, output))

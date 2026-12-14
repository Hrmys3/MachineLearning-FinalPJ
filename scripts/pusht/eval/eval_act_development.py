"""在 Push-T 开发布局 0–9 上依次运行 ACT，也可指定开发布局子集。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from mlpj.pusht.eval_batch import main


if __name__ == "__main__":
    raise SystemExit(main(description=__doc__, final_test=False))

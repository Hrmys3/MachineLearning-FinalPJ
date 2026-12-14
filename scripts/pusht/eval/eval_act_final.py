"""按冻结的 Push-T 协议一次评测全部最终布局 10–29。仅在选模与调参结束后运行。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from mlpj.pusht.eval_batch import main


if __name__ == "__main__":
    raise SystemExit(main(description=__doc__, final_test=True))

"""Run a frozen 2D ACT configuration; no implicit formal training budget."""
import argparse
from mlpj.pusht.pusht2d.bootstrap import prepare


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--stop-after-update',type=int)
    p.add_argument('--resume-from')
    a=p.parse_args()
    out=prepare(a.output)
    from mlpj.pusht.pusht2d.data import read_json
    from mlpj.pusht.pusht2d.runtime import train
    try:train(read_json(a.config),out,a.stop_after_update,a.resume_from)
    except Exception:
        import traceback
        (out/'error.txt').write_text(traceback.format_exc())
        raise


if __name__=='__main__':main()

"""Evaluate trusted local 2D ACT checkpoint on explicit development seeds."""
import argparse
from mlpj.pusht.pusht2d.bootstrap import prepare


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--seeds',type=int,nargs='+',required=True)
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or any(s<800000 or s>800099 for s in a.seeds):
        p.error('Unique development seeds 800000..800099 only; heldout evaluation requires a new frozen protocol')
    out=prepare(a.output)
    from mlpj.pusht.pusht2d.data import read_json
    from mlpj.pusht.pusht2d.runtime import evaluate
    result=evaluate(read_json(a.config),a.checkpoint,out,a.seeds)
    if any(r['error'] for r in result):raise RuntimeError('Evaluation exceptions retained in planned denominator')


if __name__=='__main__':main()

"""Audit and summarize paired decoder7 execution-horizon development evaluations."""
import argparse
import itertools
import json
import math
from pathlib import Path
import statistics

from mlpj.pusht.pusht2d.data import read_json, sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for h in (8, 16, 32):
        p.add_argument(f'--eval{h}', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    import av
    models, rows, checkpoint_hashes = {}, {}, set()
    for h in (8, 16, 32):
        root = getattr(a, f'eval{h}')
        protocol = read_json(root/'evaluation.json')
        result = read_json(root/'result.json')
        assert protocol['execution_steps'] == h and protocol['max_episode_steps'] == 300
        assert protocol['success'] == 'coverage > 0.95'
        assert protocol['seeds'] == list(range(800000,800100))
        assert sha256(protocol['checkpoint']) == protocol['sha256']
        checkpoint_hashes.add(protocol['sha256'])
        assert result['planned_episodes'] == result['completed_episodes'] == 100
        episodes = result['episodes']
        assert [r['seed'] for r in episodes] == protocol['seeds']
        videos = []
        for row in episodes:
            folder = root/f"seed_{row['seed']}"
            assert read_json(folder/'result.json') == row
            steps = [json.loads(line) for line in (folder/'steps.jsonl').read_text().splitlines()]
            assert len(steps) == row['steps']
            if not row['error']:
                assert row['success'] == (steps[-1]['coverage'] > .95)
                assert math.isclose(row['final_coverage'], steps[-1]['coverage'], abs_tol=1e-12)
                assert row['success'] or row['steps'] == 300
                with av.open(str(folder/'rollout.mp4')) as video:
                    assert float(video.streams.video[0].average_rate) == 10
                    frames = sum(1 for _ in video.decode(video=0))
                assert frames == row['steps']+1
                videos.append({'seed':row['seed'],'frames':frames,'sha256':sha256(folder/'rollout.mp4')})
        rows[h] = episodes
        n, k, z = 100, sum(r['success'] for r in episodes), 1.959963984540054
        center = (k/n+z*z/(2*n))/(1+z*z/n)
        delta = z*math.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/(1+z*z/n)
        models[h] = {'evaluation':str(root),'result_sha256':sha256(root/'result.json'),
                     'protocol':protocol,'successes':k,'planned':n,'wilson95':[center-delta,center+delta],
                     'exceptions':sum(r['error'] is not None for r in episodes),
                     'mean_max_coverage':statistics.mean(r.get('max_coverage',0) for r in episodes),
                     'mean_final_coverage':statistics.mean(r.get('final_coverage',0) for r in episodes),
                     'reach80':sum(r.get('max_coverage',0)>=.8 for r in episodes),
                     'reach80_drop20pp':sum(r.get('max_coverage',0)>=.8 and r.get('max_coverage',0)-r.get('final_coverage',0)>=.2 for r in episodes),
                     'clipped_actions':sum(r['clipped_actions'] for r in episodes),
                     'episodes':episodes,'videos':videos}
    assert len(checkpoint_hashes) == 1
    paired = {}
    for x,y in itertools.combinations((8,16,32),2):
        pairs = list(zip(rows[x],rows[y]))
        paired[f'{x}_vs_{y}'] = {
            'both_success':sum(u['success'] and v['success'] for u,v in pairs),
            'only_first':sum(u['success'] and not v['success'] for u,v in pairs),
            'only_second':sum(not u['success'] and v['success'] for u,v in pairs),
            'both_failure':sum(not u['success'] and not v['success'] for u,v in pairs)}
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output/'summary_source.py').write_bytes(Path(__file__).read_bytes())
    write_json(a.output/'summary.json',{'scope':'development, single training seed; not independent test',
                                      'models':models,'paired':paired})
    for h,m in models.items():
        print(h, {k:v for k,v in m.items() if k not in ('episodes','videos','protocol')})
    print('paired',paired)


if __name__ == '__main__':
    main()

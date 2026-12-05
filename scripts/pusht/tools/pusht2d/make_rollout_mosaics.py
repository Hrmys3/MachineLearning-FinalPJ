"""Verify 100 rollouts and render seed-ordered, real-time 4-row by 5-column mosaics."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--label',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=read(args.evaluation/'result.json')
    protocol=read(args.evaluation/'evaluation.json')
    expected=list(range(800000,800100))
    assert result['planned_episodes']==result['completed_episodes']==100
    assert protocol['seeds']==expected
    assert [e['seed'] for e in result['episodes']]==expected
    assert sha256(protocol['checkpoint'])==protocol['sha256']
    args.output.mkdir(parents=True,exist_ok=False)
    font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font=ImageFont.truetype(font_path,16)
    title_font=ImageFont.truetype(font_path,22)
    width,height=1248,1224
    tile,header,gap,top=240,40,8,64
    manifest={'model':args.label,'checkpoint_sha256':protocol['sha256'],
        'layout':{'rows':4,'columns':5,'order':'row-major ascending seed'},
        'fps':10,'dimensions':[width,height],'short_episode':'hold last frame, label HELD; no added simulation',
        'evaluation_summary_sha256':sha256(args.evaluation/'result.json'),
        'script_sha256':sha256(__file__),'groups':[]}
    for group in range(5):
        episodes=result['episodes'][20*group:20*(group+1)]
        sources=[]
        for ep in episodes:
            folder=args.evaluation/f'seed_{ep["seed"]}'
            video=folder/'rollout.mp4'
            rows=[json.loads(line) for line in (folder/'steps.jsonl').read_text().splitlines()]
            assert len(rows)==ep['steps']
            assert [r['step'] for r in rows]==list(range(1,ep['steps']+1))
            assert rows[-1]['coverage']==ep['final_coverage']
            assert max(r['coverage'] for r in rows)==ep['max_coverage']
            assert ep['success']==bool(rows[-1]['terminated'])
            assert bool(ep['success'])==(ep['final_coverage']>0.95)
            if not ep['error']:
                assert ep['success'] or (ep['truncated'] and ep['steps']==300)
            with av.open(str(video)) as container:
                assert container.streams.video[0].average_rate==10
                frames=[]
                for j,f in enumerate(container.decode(video=0)):
                    assert abs(float(f.pts*f.time_base)-j/10)<1e-4
                    rgb=f.to_ndarray(format='rgb24')
                    assert rgb.shape==(96,96,3)
                    frames.append(rgb)
            assert len(frames)==ep['steps']+1
            sources.append((ep,rows,frames,video))
        frame_count=max(len(x[2]) for x in sources)
        name=f'{args.label}_{episodes[0]["seed"]}_{episodes[-1]["seed"]}_4x5.mp4'
        dest=args.output/name
        with (args.output/f'{name}.ffmpeg.log').open('w') as log:
            proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-n','-f','rawvideo',
                '-pix_fmt','rgb24','-s',f'{width}x{height}','-r','10','-i','pipe:0','-an',
                '-c:v','libx264','-preset','fast','-crf','18','-threads','2','-pix_fmt','yuv420p',
                '-movflags','+faststart',str(dest)],stdin=subprocess.PIPE,stderr=log)
            try:
                for j in range(frame_count):
                    canvas=Image.new('RGB',(width,height),(18,23,30));draw=ImageDraw.Draw(canvas)
                    draw.text((gap,8),f'{args.label} | seeds {episodes[0]["seed"]}-{episodes[-1]["seed"]} | t={j/10:.1f}s',font=title_font,fill='white')
                    draw.text((gap,36),'10 fps, original speed | row-major order | HELD = final frame after episode end',font=font,fill=(190,195,202))
                    for i,(ep,rows,frames,video) in enumerate(sources):
                        x=gap+(i%5)*(tile+gap);y=top+gap+(i//5)*(tile+header+gap)
                        k=min(j,len(frames)-1);ended=j>=ep['steps'];held=j>ep['steps']
                        if ep['error'] and ended:state='ERROR';color=(255,90,90)
                        elif ep['success'] and ended:state='SUCCESS';color=(80,230,140)
                        elif ended:state='TIMEOUT';color=(245,185,70)
                        else:state='RUNNING';color=(190,205,225)
                        if held:state+=' HELD'
                        cov=f'{100*rows[k-1]["coverage"]:.1f}%' if k else '--'
                        draw.text((x,y),f'{ep["seed"]} | step {k}/{ep["steps"]}',font=font,fill='white')
                        draw.text((x,y+19),f'{state} | cov {cov}',font=font,fill=color)
                        canvas.paste(Image.fromarray(frames[k]).resize((tile,tile),Image.Resampling.NEAREST),(x,y+header))
                    proc.stdin.write(canvas.tobytes())
                    if j in (0,frame_count-1):canvas.save(args.output/f'{dest.stem}_{"start" if j==0 else "end"}.png')
            finally:
                proc.stdin.close()
            if proc.wait()!=0:raise RuntimeError(f'ffmpeg failed for {dest}')
        with av.open(str(dest)) as container:
            stream=container.streams.video[0]
            assert (stream.width,stream.height)==(width,height) and stream.average_rate==10
            decoded=sum(1 for frame in container.decode(video=0))
        assert decoded==frame_count
        manifest['groups'].append({'video':name,'sha256':sha256(dest),'seeds':[e['seed'] for e in episodes],
            'successes':sum(e['success'] for e in episodes),'frames':frame_count,'duration_s':frame_count/10,
            'sources':[{'seed':ep['seed'],'row':i//5+1,'column':i%5+1,'path':str(video),
                        'sha256':sha256(video),'frames':len(frames),'steps':ep['steps'],'reason':ep['reason']}
                       for i,(ep,rows,frames,video) in enumerate(sources)]})
        (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(f'Completed {name}: {frame_count} frames',flush=True)
    (args.output/'render_source.py').write_bytes(Path(__file__).read_bytes())


if __name__=='__main__':main()

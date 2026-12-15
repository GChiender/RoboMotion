"""Read each raw JPEG by archived offset. Timing measures only the extra CPU operation."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import sys,json,time,hashlib,io
import numpy as np
from PIL import Image
from .edges import outcome,veto,quick
from s2r_recovery import budget_replay as prior
from s2r_arrival.long_source import SOURCE
from s2r_rgb.fresh import SOURCE as D,CAMS,require,digest
from s2r_mission.branch import csv_out

def probe(args):
    session,cam,segment,keys=args
    directory=(SOURCE if session=='C' else D)/'同步影像'/cam
    meta=[json.loads(x) for x in (directory/f'{segment:07d}.jsonl').open()]
    out=[]
    with (directory/f'{segment:07d}.mjpg').open('rb') as stream:
        for i,seq,ref,board in keys:
            m=meta[i]
            require(m['sequence']==seq and m['board_unix_ns']==board,'frame key')
            stream.seek(m['offset_bytes'])
            b=stream.read(m['length_bytes'])
            require(hashlib.sha256(b).hexdigest()==ref['sha256'],'hash')
            with Image.open(io.BytesIO(b)) as im:
                im.load()
                require(im.mode=='RGB' and im.size==(1280,720),'shape')
                t=time.perf_counter_ns()
                v=quick(im,0)
                elapsed=time.perf_counter_ns()-t
                require(v==outcome(im,0),"changed decision")
                old=ref['full']
                out.append(dict(session=session,seq=seq,cam=cam,board_ns=board,segment=segment,idx=i,sha=ref['sha256'],
                      alarm=int(old['alarm']),edge=int(v==2),after=int(veto(v,old)),strict_positive=int(ref['first']['alarm']),ns=elapsed))
    return out

def run(out):
    jobs=defaultdict(list)
    for s in ('C','D'):
        p=prior.ROOT if s=='C' else prior.D
        g=p/('replay/gpu.jsonl' if s=='C' else 'gpu.jsonl')
        frames=p/('clock/frames.jsonl' if s=='C' else 'frames.jsonl')
        for path in (g,frames):
            require(digest(path)==prior.HASH[path],'source')
        rows=prior.read(g)
        frames=prior.read(frames)
        require(len(frames)==2*len(rows),'coverage')
        for i,r in enumerate(rows):
            for c,(image,frame) in enumerate(zip(r['views'],frames[2*i:2*i+2],strict=True)):
                require(image['camera']==frame['camera']==CAMS[c] and i==frame['seq'] and
                        r['seq']==frame.get('source_seq',i),'source order')
                jobs[s,CAMS[c],frame['segment']].append((frame['idx'],r['seq'],image,frame['board_ns']))
    out.mkdir()
    with ProcessPoolExecutor(4) as pool:
        rows=[x for block in pool.map(probe,[(*k,v) for k,v in jobs.items()]) for x in block]
    rows.sort(key=lambda x:(x['session'],x['seq'],x['cam']))
    require(len(rows)==23402 and all(x['after']>=x['alarm'] for x in rows),'count')
    csv_out(out/'原图逐帧.csv',[{k:v for k,v in r.items() if k!='ns'} for r in rows])
    csv_out(out/'额外耗时.csv',[dict(session=r['session'],seq=r['seq'],cam=r['cam'],ns=r['ns']) for r in rows])
    totals=[]
    for s in ('C','D'):
        group=[r for r in rows if r['session']==s]
        pairs=list(zip(group[::2],group[1::2],strict=True))
        require(all(a['seq']==b['seq'] and (a['cam'],b['cam'])==CAMS for a,b in pairs),'pair')
        for cam in (*CAMS,'both'):
            part=[(a,b) if cam=='both' else (a,) if cam==CAMS[0] else (b,) for a,b in pairs]
            counts={k:sum(max(v[k] for v in rr) for rr in part) for k in ('edge','alarm','after')}
            totals.append(dict(session=s,cam=cam,samples=len(part),**counts,extra=counts['after']-counts['alarm']))
            print(totals[-1],np.percentile([sum(v['ns'] for v in rr) for rr in part],[50,95,99,100])/1e6)
    csv_out(out/'原图汇总.csv',totals)

if __name__=='__main__':run(Path(sys.argv[1]))

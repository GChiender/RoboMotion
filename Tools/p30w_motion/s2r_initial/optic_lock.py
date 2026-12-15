"""Commit the visual events and decision boundaries before opening motion data."""
import csv,json,sys
from pathlib import Path
import numpy as np
from .optic import table,intervals,f,offline


def read(path):
    with path.open() as fp:return list(csv.DictReader(fp))


def settled(dx,last,limit):
    for i in range(last+1,limit-4):
        if max(abs(x) for x in dx[i:i+5])<1.:return i
    return None


def scale(xs):
    mode=[x for x in xs if x<1.1*min(xs)]
    if len(mode)<8:raise ValueError('no dense fundamental')
    return float(np.median(mode))


def laps(pixels,unit):
    n=round(pixels/unit)
    if n<1 or abs(pixels/unit-n)>.1:raise ValueError('alias')
    return n


def main(out):
    cands=read(out/'回环候选.csv')
    per={}
    windows=[]
    arcs=None
    for cam in f.CAMS:
        rows=read(out/(cam+'.csv'))
        times=[int(r['board_ns']) for r in rows]
        dx=np.asarray([float(r['dx']) if int(r['n'])>=3 else 0. for r in rows])
        found=intervals(dx)
        if arcs is not None and found!=arcs:raise ValueError('disagreement')
        arcs=found
        good=[r for r in cands if r['agree']=='1' and r['camera']==cam]
        unit=scale([float(r['pixels']) for r in good if r['event']=='1'])
        print(cam,'px/turn',unit)
        for r in good:
            n=laps(float(r['pixels']),unit)
            z=(int(r['event']),n,int(r['i']))
            pair=per.setdefault(z,{})
            if cam in pair:raise ValueError('ambiguous')
            pair[cam]=r
        for e,(a,b,sign) in enumerate(arcs,1):
            limit=min(arcs[e][0] if e<len(arcs) else len(dx),b+21)
            if any(int(r['n'])<3 or r['fault'] for r in rows[a:limit]):raise ValueError('bad motion/stop coverage')
            rest=settled(dx,b,limit)
            windows.append(dict(event=e,camera=cam,sign=sign,first=a-1,last=b,px_per_turn=unit,
                    start_ns=times[a-1],end_ns=times[b],rest_first=rest,rest_limit=limit,
                    rest_start_ns=times[rest-1] if rest else None,rest_confirm_ns=times[rest+4] if rest else None,
                    degree=sum(dx[a:b+1])*360/unit,min_support=min(int(r['n']) for r in rows[a:b+1])))
    paired=[]
    for (event,n,i),pair in sorted(per.items()):
        if len(pair)!=2:continue
        a,b=[pair[c] for c in f.CAMS]
        if a['sign']!=b['sign']:raise ValueError('sign')
        t0,t1=(int(a['start_ns'])+int(b['start_ns']))//2,(int(a['return_ns'])+int(b['return_ns']))//2
        diff=int(a['return_ns'])-int(b['return_ns'])-int(a['start_ns'])+int(b['start_ns'])
        paired.append(dict(event=event,turns=n,sign=int(a['sign']),i=i,j0=a['j'],j2=b['j'],
                            start_ns=t0,return_ns=t1,period_ms=(t1-t0)/1e6,period_diff_ms=diff/1e6,
                            left_ns=min(int(a['left_ns']),int(b['left_ns'])),
                            right_ns=max(int(a['right_ns']),int(b['right_ns'])),degree=int(a['sign'])*n*360))
    table(out/'纯视觉长转.csv',windows)
    table(out/'双路回环.csv',paired)
    print('dual',len(paired),'windows',len(windows))
    base=Path(__file__).resolve().parent
    codes={p.name:f.digest(p) for p in [base/m for m in ['optic.py','optic_loop.py','optic_lock.py']]}
    files={p.name:f.digest(p) for p in sorted(out.iterdir()) if p.name in
           ['回环候选.csv','片源.json','video0.csv','video2.csv','纯视觉长转.csv','双路回环.csv']}
    with (out/'视觉锁定.json').open('x') as fp:
        json.dump(dict(files=files,code=codes,reference='event 1 only',camera=f.CAMS,manifest=f.MANIFEST),
                  fp,ensure_ascii=False,indent=2)
    print(f.digest(out/'视觉锁定.json'))


if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]))

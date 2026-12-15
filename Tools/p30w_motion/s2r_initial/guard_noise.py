"""P52-only post-selection counterexample: sensor phase sensitivity."""
import math,sys,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from . import guard as g,guard_score as s


def shift(age,phase):
    if age<2200:return (0.,0.,0.)
    u=age+phase
    return .0002*math.sin(.031*u),.0002*math.cos(.027*u),.008*math.cos(.041*u)


def work(task):
    out,j=task
    with patch.object(g,'noise',lambda case,age:shift(age,j['phase'])):
        return g.simulate((out,j))


def jobs():
    subset=[item for item in g.matrix() if item['scene']['id']=='P52' and item['case']=='jitter']
    results=[]
    for p in range(-90,91,15):
        if p==0:continue
        suffix=('N' if p<0 else 'P')+str(abs(p))
        for j in subset:
            results.append(dict(j,name=j['name']+suffix,mode=j['mode']+suffix,phase=p))
    return results


def main(out,run):
    cfg=jobs()
    if run=='run':
        out.mkdir()
        g.m.write(out/'design.json',cfg)
        with ProcessPoolExecutor(max_workers=6) as pool:
            results=list(pool.map(work,[(out,j) for j in cfg]))
        g.m.write(out/'results.json',results)
    else:
        s.need(cfg==s.read(out/'design.json'),'phase design')
        results=s.read(out/'results.json')
    rows=[]
    for i in range(0,len(cfg),2):
        a,b=cfg[i:i+2]
        _,comparison,_=s.pair((out,'phase',a,b,results[i],results[i+1]))
        rows.append(dict(phase_ms=a['phase'],**comparison))
    dest=out/'相位.csv'
    if run=='run':
        with dest.open('x',encoding='utf-8-sig',newline='') as file:
            w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    else:
        with dest.open(encoding='utf-8-sig',newline='') as file:
            s.need([{k:str(v) if v is not None else '' for k,v in r.items()} for r in rows]
                    ==list(csv.DictReader(file)),'phase readback')
    for model in ('sr9','fit1'):
        chosen=[r for r in rows if r['model']==model]
        print(model,len(chosen),[sum(r[k] for r in chosen) for k in ['old_resumed','new_resumed','old_bad_resume','new_bad_resume']],
            [(r['phase_ms'],r['delta_resumed']) for r in chosen if r['delta_resumed']])


if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])

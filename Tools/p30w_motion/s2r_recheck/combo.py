"""Check A0 candidates against a second training record before comparing other histories."""
from pathlib import Path
import json,sys
from concurrent.futures import ProcessPoolExecutor
from . import support as s,diagonal as d,doubles
from .support import require,sha,write,st


def keep(row,base):
    if row['depth_mm']>10:return False
    for k,r in base['scores'].items():
        q=row['scores'][k]
        if q['passed_axes']<r['passed_axes'] or r['passed'] and not q['passed']:return False
    def passed(x):
        return {(k,e['joint']) for k,values in x['edges'].items() for e in values
                 if e['pair'] and e['pair']['interval_within_4ms']}
    return passed(row)>=passed(base)


def run(src,legacy,out):
    prior=out.parent/'对角支撑/frozen.json'
    raw=json.loads(prior.read_text())['train']
    base=raw[d.GRID.index(d.BASE)]
    allowed=[r for r in raw if keep(r,base)]
    out.mkdir()
    write(out/'plan.json',dict(script=sha(Path(__file__)),prior=sha(prior),train=['A0','B6'],
            checked=['A1','A2','A3','C79','C184','D27'],allowed=[x['params'] for x in allowed]))
    with ProcessPoolExecutor(max_workers=7) as pool:
        train=list(pool.map(d.one,[(src,legacy,None,'B6','train',tuple(r['params'])) for r in allowed]))
        b=next(x for x in train if x['params']==d.BASE)
        ranked=[]
        for r,z in zip(allowed,train):
            if keep(z,b):
                change=d.ranking(r)[0]
                ranked.append((change[2],max(change[4],s.rank([z])[3]),z['params']))
        picked={'both':min(ranked)[-1],'offset':min(x for x in ranked if x[-1][0]==0)[-1]}
        print('eligible',ranked,'pick',picked,flush=True)
        unique={p:k for k,p in picked.items()}
        write(out/'frozen.json',dict(train=train,picked=picked,unique=[(v,k) for k,v in unique.items()],ranked=ranked))
        rows=list(pool.map(d.one,[(src,legacy,out,n,k,p) for p,k in unique.items()
            for n in ('A0','B6','A1','A2','A3','C79','C184','D27')]))
    for z in rows:
        if z['segment'] in ('A0','B6'):
            compare=allowed if z['segment']=='A0' else train
            require(json.loads(json.dumps(dict(z,model='train'))) in json.loads(json.dumps(compare)),'check')
        print(z['segment'],z['model'],[(k,int(x['passed']),x['passed_axes'],round(max(x['leg_rad']),5),
              round(max(x['gyro_rad_s']),5)) for k,x in z['scores'].items()])
    st.tables(out,rows)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))

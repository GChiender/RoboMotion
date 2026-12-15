"""Second, exploratory dry friction model driven only by simulated wheel velocity."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys,json
import numpy as np
from . import roll,run
from .roll import real,require,sha,HERE
from .parameters import LEFT,RIGHT,MEASURES
from .evaluate import clip

FIX='loss075_firm'
GRID={f'C{int(c*100):02}_v{int(v*100):03}':(c,v) for c in (.05,.25,.50) for v in (.05,.2,.50,1.)}
ALL={FIX:(.75,.2),**GRID}
SCORES=(*MEASURES,*('post_'+m for m in run.METRICS))

def limit(omega,tail,scale):
    w=np.asarray(omega,dtype=float)
    if w.shape!=(4,) or not np.isfinite(w).all() or not 0<tail<=.75 or not 0<scale<=1:
        raise ValueError('invalid friction input')
    return tail+(.75-tail)*np.exp(-(w/scale)**2)

def worker(job):
    k,name=job
    tail,scale=ALL[name]
    checks=[]
    class Solver(roll.Monitor):
        def step(self,m,d):
            if not self.ready:return super().step(m,d)
            maxima=limit(d.qvel[self.ids],tail,scale)
            m.dof_frictionloss[self.ids]=maxima
            super().step(m,d)
            if not np.array_equal(d.efc_frictionloss[self.ci],maxima):raise ValueError('inactive friction')
            delta=abs(self.log[self.i-1,:,3])-maxima
            if max(delta)>1.e-9:raise ValueError('constraint overflow')
            if self.i==len(self.log):checks.append(self.i)
    with patch.object(roll,'Monitor',Solver):
        if k in run.TURN:
            row,axes=run.transfer((k,FIX))
            result={'转向':[row],'转向逐轴':axes}
        else:result=clip(k,FIX,INPUTS)
    require(len(checks)==(1 if k in run.TURN else 2),'missing check')
    for batch in result.values():
        for row in batch:
            require(row['arm']==FIX,'wrong model')
            row['arm']=name
    print('solved',k,name,sum(checks),flush=True)
    return result

def runset(out,keys,names,n):
    out.mkdir()
    ret={}
    with ProcessPoolExecutor(n) as pool:
        for r in pool.map(worker,[(k,name) for k in keys for name in names]):
            for key,rows in r.items():ret.setdefault(key,[]).extend(rows)
    for field,rows in ret.items():real.table(out/(field+'.csv'),rows)
    return ret

def rank(root):
    cells=real.load_rows(root/'变速/左移/评估.csv')
    baseline=real.load_rows(root/'左移/评估.csv')
    data={(r['clip'],r['arm']):r for r in cells}
    require(len(cells)==len(data)==len(ALL)*2 and set(data)=={(s,n) for s in LEFT for n in ALL},'matrix')
    ref={r['clip']:r for r in baseline if r['arm']=='SR9'}
    records=[]
    for n in GRID:
        rows=[data[k,n] for k in LEFT]
        ok=all(r['valid']=='True' for r in rows)
        ratios=[float(r[f])/float(ref[r['clip']][f]) for r in rows for f in SCORES] if ok else []
        require(np.isfinite(ratios).all(),'score')
        records.append(dict(arm=n,valid=ok,score=np.mean(ratios) if ok else None))
    return min((r['score'],r['arm']) for r in records if r['valid'])[1],records

def proof(root):
    out=root/'变速'
    return dict(script=sha(Path(__file__)),plan=sha(HERE/'变速计划.md'),parent=sha(root/'冻结.json'),
        fit=sha(out/'左移/评估.csv'),choice=sha(out/'选择.csv'),selected=rank(root)[0],
        observations=list(SCORES),device=False,independent=False,grid={k:list(v) for k,v in GRID.items()})

def main(root,n):
    global INPUTS
    INPUTS=roll.prepare()
    run.INPUTS=INPUTS
    require(run.lock(root)==FIX and 1<=n<=16,'wrong base')
    out=root/'变速'
    out.mkdir()
    runset(out/'左移',LEFT,list(ALL),n)
    for f in (root/'左移').glob('*.csv'):
        def fixed(p):return [r for r in real.load_rows(p) if r['arm']==FIX]
        require(fixed(f)==fixed(out/'左移'/f.name),'did not replicate fixed model '+f.name)
    best,scores=rank(root)
    real.table(out/'选择.csv',scores)
    real.save(out/'冻结.json',proof(root))
    print('LOCKED',best,flush=True)
    saved=json.loads((out/'冻结.json').read_text())
    require(saved==proof(root) and saved['selected']==best,'freeze')
    runset(out/'右移',RIGHT,[best],n)
    runset(out/'转向',run.TURN,[best],n)
    require(saved==proof(root),'changed')
    print('CHECKED',best)

if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))

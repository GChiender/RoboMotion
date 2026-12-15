"""Freeze six C clips before opening C manual and D. Only historical measurements."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys,csv,json
import numpy as np
from .sync_math import GRID,choose
from .sync_score import ids,loss,score,parts,frame_drift,resample
from .sync_inputs import HERE,PINS,TRAIN,REPLAY,process,sha,require

def put(file,data):
    with file.open('x',encoding='utf-8') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)

def save(file,rows):
    if not rows:raise ValueError('empty '+file.name)
    with file.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def code():
    return {f.name:sha(f) for f in [HERE/'plan.md']+[Path(__file__).with_name('sync_'+n+'.py') for n in
          ('inputs','math','score','run')]}

def report(phase,rows,which):
    ok=[r for r in rows if r['state']=='ok']
    selected=parts(ok)
    selected.extend([(e,[r for r in ok if r['event']==e and r['signed']])
                     for e in dict.fromkeys(x['event'] for x in rows)])
    if phase=='D':
        for side,v in [('pad_left',1),('pad_right',-1)]:
            selected.append((side,[r for r in ok if r['pad'] is not None and v*r['pad']>.02]))
    output={k:[] for k in ('增量','扫描','分块','累计','分窗')}
    for group,x in selected:
        if not x:continue
        costs=loss(x)
        tag=dict(phase=phase,group=group,n=len(x),best=choose(costs.mean(0)))
        for position in dict.fromkeys([0,11,which,tag['best']]):
            if position is not None:output['增量'].append(dict(**tag,ms=position,**score(x,position)))
        for off,sq in zip(GRID,costs.mean(0)):
            output['扫描'].append(dict(**tag,ms=off,rmse=np.sqrt(sq)))
        for mode in ('event','block'):
            output['分块'].append(dict(**tag,unit=mode,**resample(costs,ids(x),which,mode)))
        if group in ('active','left','right','timely','max10','pad_left','pad_right','all'):
            a,b=frame_drift(x,which,phase,group)
            output['累计'].extend(b)
            output['分窗'].extend(a)
    return output

def frames(rows,which):
    out=[]
    for r in rows:
        row={k:v for k,v in r.items() if k not in ('obs','gyro')}
        for cam,j in [('rear',0),('front',1)]:
            for k in ['image','baseline','fit']:
                value=None if r['state']!='ok' else (r['obs'][j] if k=='image' else
                     r['gyro'][j,31 if k=='baseline' else 20+which])
                for i,dim in enumerate('xyz'):
                    row[cam+'_'+k+'_'+dim]=None if value is None else float(value[i])
        out.append(row)
    return out

def phase(out,training):
    prefix='C' if training else '验证'
    if training:
        out.mkdir()
    else:
        frozen=json.loads((out/'冻结.json').read_text())
        require(code()==frozen['code'] and all(sha(out/n)==h for n,h in frozen['tables'].items()),'training changed')
        which=frozen['lag_ms']
    cases=TRAIN if training else REPLAY
    with ProcessPoolExecutor(4) as pool:data=list(pool.map(process,cases))
    rows=[x for k,group,_,_ in data for x in group]
    ledger=[x for _,_,frames_,_ in data for x in frames_]
    provenance={k:item for k,_,_,item in data}
    if training:
        chosen=[x for x in rows if x['state']=='ok' and x['signed']]
        require(len(chosen)>=100 and len({x['event'] for x in chosen})>=4,'weak signal')
        which=choose(loss(chosen).mean(0))
        require(which is not None,'no excitation')
        groups=[('train',rows)]
    else:
        groups=[(g,[x for x in rows if x['event'].startswith(g[0])]) for g in ('Cmanual','D')]
        with (out/'C图像.csv').open(encoding='utf-8-sig') as f:
            prior={r['sha256'] for r in csv.DictReader(f)}
        require(not prior.intersection(x['sha256'] for x in ledger),'overlap')
    print(prefix,'locked_ms',which,len(ledger),len(rows),Counter(r['state'] for r in rows),flush=True)
    result=[report(g,items,which) for g,items in groups]
    bundle={name:[r for q in result for r in q[name]] for name in result[0]}
    bundle['图像']=ledger
    bundle['时段']=frames(rows,which)
    for name,table in bundle.items():save(out/(prefix+name+'.csv'),table)
    record=dict(code=code(),lag_ms=which,tables={f.name:sha(f) for f in sorted(out.glob(prefix+'*.csv'))},
        inputs={p.name:h for p,h in PINS.items()},cases=provenance)
    put(out/('冻结.json' if training else '验证.json'),record)
    for r in bundle['增量']:
        if r['group']=='active':print(r,flush=True)
if __name__=='__main__':
    require(sys.argv[1] in ('train','replay'),'unknown command')
    phase(Path(sys.argv[2]),sys.argv[1]=='train')

"""Recover the exact former scoreboard on frozen trajectories. No parameter selection."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
from s2r_jointpatrol import turn_score as previous
from .motion_run import SOURCE,sha,require,real,output,integrate

REFERENCE=SOURCE.parents[1]/'task_p30w_s2r_jointpatrol/turn/正式'
FILES={'全程.csv':'cc157ed63edbe65901a53b523ec654136128772e21ac20f2d8ca7a05d0f7ed57',
       '制动.csv':'3b8ac87e11c4d668fbe9e7bb26300d07d2043f8edaae6306eea383d4527adcf1'}

def run(job):
    mode,pct,states=job
    _,r,a,labels=previous.archive('D12')
    z,_,_,record=integrate('D1',r,a,pct,mode)
    proof,=[x for x in states if x['key']=='D1' and x['mode']==mode and int(x['pct'])==pct]
    require(all(proof[k]==str(v) for k,v in record.items()),'changed trajectory')
    tag=dict(sequence='D12',arm='base' if mode=='native' else mode,pct=pct)
    axes,times,windows=[],[],[]
    prior={row['event']:row for row in real.load_rows(previous.OLD)}
    full=previous.whole(tag,z,r,a,axes)
    previous.brakes(tag,r,a,labels,z,prior,times,windows)
    require(full['corrections']==0 and full['state_sha']==proof['state'],'injection')
    if mode=='native':
        for f,now in [('全程.csv',[full]),('制动.csv',windows)]:
            rows=[x for x in real.load_rows(REFERENCE/f) if x['sequence']=='D12' and x['arm']=='base']
            require(len(rows)==len(now) and all(str(b[k])==v for a,b in zip(rows,now) for k,v in a.items()),'old score')
    return dict(历史时钟=[full],全场逐轴=axes,制动=windows,切换=times)

def check(dest):
    for f,digest in FILES.items():require(sha(REFERENCE/f)==digest,f)
    require(sha(previous.OLD)==previous.PIN,'brake')
    frozen=json.loads((dest/'冻结.json').read_text())
    states=real.load_rows(dest/'运行.csv')
    with ProcessPoolExecutor(5) as pool:
        chunks=list(pool.map(run,[(m,p,states) for m,p in frozen['checks']]))
    for k in chunks[0]:output(dest,k,sum([chunk[k] for chunk in chunks],[]))

if __name__=='__main__':check(Path(sys.argv[1]))

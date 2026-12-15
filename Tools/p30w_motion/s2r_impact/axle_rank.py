"""Equal-event selection and leave-one-event-out sensitivity."""
from .axle_roll import GRID,NEED,PLAN,q,e,np,versions
from pathlib import Path
import csv,json,sys
FIELDS=('RL','RR','wheel','leg','gyro','mit','tilt_deg')

def choose(rows,cases):
    cases=tuple(cases)
    NEED(set(cases)<=set(q.TRAIN) and len(cases) in (3,4) and len(set(cases))==len(cases),'development only')
    by={(a['case'],a['mode']):a for a in rows}
    NEED(len(by)==len(rows)and set(by)=={(k,m)for k in cases for m in ['base',*GRID]},'missing or duplicate')
    report=[]
    for mode,params in GRID.items():
        items=[by[k,mode]for k in cases]
        ref=np.array([[float(by[k,'m57'][f])for f in FIELDS] for k in cases])
        NEED((ref>0).all() and np.isfinite(ref).all(),'bad reference')
        ratios=np.array([[float(r[f])for f in FIELDS]for r in items])/ref
        NEED(np.isfinite(ratios).all() and ratios.min()>=0,'bad metric')
        mean=ratios.mean(0)
        J=ratios@[2,2,2,1,1,1,1]/10
        valid=all(float(a['clipped'])==0 and 0<=float(a['closure'])<.003 for a in items)
        safe=valid and mean.max()<=1.05 and ratios[:,3:].max()<=1.15
        report.append(dict(mode=mode,score=(J.mean()+J.max())/2,worst_case=cases[np.argmax(J)],
            eligible=int(safe),valid=int(valid),max_other=ratios[:,3:].max(),**dict(zip(FIELDS,mean))))
    NEED(any(a['eligible']for a in report),'no valid candidate')
    return best(report,'eligible'),report

def best(report,key):
    return min((a for a in report if a[key]),key=lambda a:a['score'])['mode']

def controls(winner):
    by={v:m for m,v in GRID.items()}
    restore={}
    for i,field in enumerate(('spring','shape','depth','drive')):
        reset=list(GRID[winner])
        reset[i]=GRID['m57'][i]
        restore[field]=by[tuple(reset)]
    return restore

def hashes(out):
    return dict(code={**versions(),'axle_rank.py':e.sha(Path(__file__))},
                dev={p:e.sha(out/p)for p in ('开发误差.csv','开发预测.json','评分.csv')})

def spec(out):
    with (out/'开发误差.csv').open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
    winner,report=choose(rows,q.TRAIN)
    alt=best(report,'valid')
    stability={}
    for k in q.TRAIN:
        sub=[j for j in q.TRAIN if j!=k]
        stability[k]=choose([r for r in rows if r['case']!=k],sub)[0]
    restore=controls(winner)
    modes=list(dict.fromkeys(['base','m57',winner,alt,*restore.values()]))
    return dict(winner=winner,unconstrained=alt,drop_each=stability,ablations=restore,modes=modes),report

def freeze(search,out):
    out.mkdir()
    info=json.loads((search/'预测.json').read_text())
    NEED(info['versions']==versions(),'version')
    for name,dest in [('预测.json','开发预测.json'),('开发误差.csv','开发误差.csv')]:
        with (out/dest).open('xb')as f:f.write((search/name).read_bytes())
    record,report=spec(out)
    e.table(out/'评分.csv',report)
    print(record,GRID[record['winner']])
    e.write(out/'冻结.json',dict(**record,hashes=hashes(out)))

def verify(out):
    info=json.loads((out/'冻结.json').read_text())
    NEED(info==dict(**spec(out)[0],hashes=hashes(out)),'configuration changed')
    return info['modes']

if __name__=='__main__':freeze(*map(Path,sys.argv[1:]))

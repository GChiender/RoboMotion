import numpy as np
from .pair_history import M,require,advance
def integrate(pred,t,w,start,j):
    require(0<=j<len(t) and t[0]<=start<=t[j],'no bracket')
    i=int(t.searchsorted(start,'right')-1)
    for k in range(i+1,j+1):
        dt=t[k]-t[k-1]
        require(0<dt<=10*M,'gap')
        span=t[k]-max(start,t[k-1])
        lo=w[k] + (w[k-1]-w[k])*(span/dt)
        pred=advance(pred,np.degrees((lo+w[k])*.5*(span/1e9)))
    return pred

from .pair_history import locked,imu_data,raw,sample,yaw,wrap,sha
from .pair_run import table,BASE
from .pair_arrival import source
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import defaultdict
import sys,json,csv,gzip

def packets(event,meta):
    s=event[0]
    imu=imu_data(event,meta)
    t,host,q=imu
    rates=[]
    for name,digest in sorted(meta['inputs'].items()):
        if not name.endswith('.jsonl.gz'):continue
        f=raw.BASE/'P30W_运动采集'/raw.SOURCES[s][0]/'raw'/name
        require(sha(f)==digest,'source')
        with gzip.open(f,'rb') as g:
            for line in g:
                if b'"latentos/imu"' not in line:continue
                _,h,topic,payload=json.loads(line)
                stamp,x=raw.decode('imu',bytes.fromhex(payload))
                require(stamp==t[len(rates)] and h==host[len(rates)],'order')
                rates.append(x[3:6])
    w=np.array(rates)
    require(len(w)==len(t) and np.isfinite(w).all(),'rates')
    return imu,w

def measure():
    source=locked()
    with (BASE/'正式/到达配对.csv').open(encoding='utf-8-sig') as f:cases=list(csv.DictReader(f))
    for event,meta in sorted(source['验证.json']['cases'].items()):
        imu,w=packets(event,meta)
        t,h,q=imu
        steps={(cam,int(r[cam+'_seq'])):r for r in source['验证时段.csv'] if r['event']==event and r['state']=='ok'
                 for cam in ('rear','front')}
        for r in cases:
            if r['event']!=event:continue
            out={k:r[k] for k in ('event','n','strict','separate','rear_seq','front_seq','packet_board','packet_age')}
            j=int(t.searchsorted(int(r['packet_board'])))
            require(t[j]==int(r['packet_board']) and h[j]<int(r['pair_ready'])<=h[j+1],'causality')
            for cam in ('rear','front'):
                i=int(r[cam+'_seq'])
                n=int(r['n'])
                start=int(steps[cam,i][cam+'_a'])+11*M
                pred=sample(imu,start)[0]
                for k in range(i,i+n):
                    row=steps[cam,k]
                    pred=advance(pred,[float(row[cam+'_image_'+x]) for x in 'xyz'])
                end=int(row[cam+'_b'])+11*M
                require(abs(wrap(yaw(q[j])-yaw(pred))-float(r[cam+'_last']))<1e-7,'wrong baseline')
                try:
                    now=integrate(pred,t,w,end,j)
                except ValueError as exc:
                    if str(exc)!='gap':raise
                    out[cam]=None
                else:out[cam]=wrap(yaw(q[j])-yaw(now))
            ok=all(out[k] is not None for k in ('rear','front'))
            mean=(out['rear']+out['front'])/2 if ok else None
            yield dict(**out,ok=int(ok),aligned=float(r['aligned']),latest=float(r['latest']),forward=mean)

def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:
        for sub in range(int(r['separate'])+1):
            groups[r['event'][0],int(r['n']),sub].append(r)
    for (sid,n,sep),items in sorted(groups.items()):
        kept=[r for r in items if r['ok']]
        row=dict(session=sid,n=n,separate=sep,total=len(items),usable=len(kept))
        for k in ('aligned','latest','forward'):
            v=[abs(x[k]) for x in kept]
            for p in [50,95,100]:row[k+str(p)]=float(np.percentile(v,p)) if v else None
            row[k+'_over']=sum(x>1.5 for x in v)
        yield row

if __name__=='__main__':
    mode,=sys.argv[1:]
    require(json.loads((BASE/'到达方案.json').read_text())==source(),'prior')
    files=(BASE/'到达方案.json',BASE/'正式/到达配对.csv',BASE/'forward_plan.md',Path(__file__))
    lock={p.name:sha(p) for p in files}
    if mode=='freeze':
        with (BASE/'前推方案.json').open('x') as f:json.dump(lock,f,ensure_ascii=False,indent=2)
    elif mode in ('run','verify'):
        require(json.loads((BASE/'前推方案.json').read_text())==lock,'version')
        rows=list(measure())
        require(len(rows)==884,'count')
        for name,items in [('前推',rows),('前推汇总',list(aggregate(rows)))]:
            path=BASE/'正式'/(name+'.csv')
            if mode=='run':table(path,items)
            else:
                with TemporaryDirectory(dir=BASE) as folder:
                    dest=Path(folder)/path.name
                    table(dest,items)
                    require(sha(dest)==sha(path),'rebuild')
            print(name,mode,len(items))
    else:raise ValueError(mode)

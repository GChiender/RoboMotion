"""Secondary, post-hoc comparison at actual dual-frame reception time."""
import numpy as np

def received(times,now):
    j=int(times.searchsorted(now,'left'))-1
    if j<0:raise ValueError('no causal packet')
    return j

import sys,json,csv
from collections import defaultdict
from tempfile import TemporaryDirectory
from pathlib import Path
from .pair_history import locked,imu_data,sample,wrap,yaw,sha,require,M
from .pair_run import BASE,freeze,table

def measure():
    # Reuse the checked attitude residual. Add yaw(latest) - yaw(matched)
    # to emulate an estimate compared with the wrong endpoint.
    folder=BASE/'正式'
    source=locked()
    with (folder/'实录窗.csv').open(encoding='utf-8-sig') as f:data=list(csv.DictReader(f))
    for event,meta in sorted(source['验证.json']['cases'].items()):
        imu=imu_data(event,meta)
        t,host,q=imu
        for r in data:
            if r['event']!=event:continue
            end=max(int(r[k+'_host']) for k in ('rear','front'))
            j=received(host,end)
            require(host[j]<end and j+1<len(host) and host[j+1]>=end,'incomplete support')
            result={k:r[k] for k in ('event','n','strict','separate','rear_seq','front_seq','agree')}
            result.update(pair_ready=end,packet_host=host[j],packet_board=t[j],packet_age=(end-host[j])/M)
            for cam in ('rear','front'):
                when=int(r[cam+'_end'])
                aligned,rx=sample(imu,when)
                require(rx==int(r[cam+'_imu']),'wrong interpolation')
                result[cam+'_host_lead']=(end-rx)/M
                result[cam+'_board_ahead']=(t[j]-when)/M
                result[cam+'_last']=wrap(float(r[cam])+yaw(q[j])-yaw(aligned))
            newest=.5*(result['rear_last']+result['front_last'])
            require(abs(result['rear_last']-result['front_last'])<90,'ambiguous')
            yield dict(**result,aligned=float(r['mean']),latest=newest,old=float(r['old_mean']),
                       ready=int(int(r['ready_host'])<=end),latest_alarm=int(abs(newest)>1.5),aligned_alarm=int(r['alarm']))

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        for part in ['all']+(['strict'] if int(r['strict']) else []):
            for separate in range(1+int(r['separate'])):
                groups[r['event'][0],int(r['n']),part,separate].append(r)
    for (sid,n,part,separate),group in sorted(groups.items()):
        base=dict(session=sid,n=n,part=part,separate=separate,windows=len(group),ready=sum(x['ready'] for x in group),
             latest_alarm=sum(x['latest_alarm'] for x in group),aligned_alarm=sum(x['aligned_alarm'] for x in group),
             latest_only=sum(x['latest_alarm'] and not x['aligned_alarm'] for x in group))
        for k in ('rear_host_lead','front_host_lead','rear_board_ahead','front_board_ahead','packet_age','aligned','latest','old'):
            values=np.array([x[k] for x in group])
            if k in ('aligned','latest','old'):values=abs(values)
            for p in (0,50,95,100):
                base[k+'_'+str(p)]=float(np.percentile(values,p))
        yield base

def source():
    require(freeze()==json.loads((BASE/'正式/冻结.json').read_text()),'source')
    return {f.name:sha(f) for f in [Path(__file__),BASE/'正式/冻结.json',BASE/'正式/实录窗.csv',BASE/'arrival_plan.md']}

if __name__=='__main__':
    mode,=sys.argv[1:]
    target=BASE/'正式'
    if mode=='freeze':
        with (BASE/'到达方案.json').open('x') as f:json.dump(source(),f,ensure_ascii=False,indent=2)
    elif mode in ('run','verify'):
        require(source()==json.loads((BASE/'到达方案.json').read_text()),'changed')
        rows=list(measure())
        require(len(rows)==884,'windows')
        stats=list(summarize(rows))
        for name,items in [('到达配对',rows),('到达统计',stats)]:
            path=target/(name+'.csv')
            if mode=='run':table(path,items)
            else:
                with TemporaryDirectory(dir=BASE) as folder:
                    dest=Path(folder)/path.name
                    table(dest,items)
                    require(sha(dest)==sha(path),'rebuild')
            print(name,mode,len(items))
    else:raise ValueError(mode)

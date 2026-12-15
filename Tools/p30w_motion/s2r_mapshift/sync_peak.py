"""Post-hoc sensitivity of drift to small alternating attitude increments."""
from collections import defaultdict
from pathlib import Path
import sys
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
from .sync_pose import source,read,save,sha,HERE,put,require,M

def cadence(t,w,q):
    pose=R.from_quat(q)
    angle=(pose[:-1].inv()*pose[1:]).as_rotvec()[:,2]
    dt=np.diff(t)/M
    rate=.5*(w[:-1,2]+w[1:,2])
    mask=(dt>=4)&(dt<=6)&(abs(rate)>=.4)
    equiv=np.divide(1e3*angle,rate,out=np.zeros(len(rate)),where=mask)
    return np.where(abs(equiv-2.5)<.25,-1,np.where(abs(equiv-7.5)<.25,1,0))

def touches(t,flags,a,b):
    return np.count_nonzero(flags[max(0,t.searchsorted(a,'right')-1):t.searchsorted(b)])

def consensus(rear,front):
    a,b=map(np.array,(rear,front))
    match=abs(a-b)<=.6
    v=(a+b)*.5
    return dict(agree=int(sum(match)),agree_over06=int(sum(match&(abs(v)>.6))),
                agree_peak=float(max(abs(v[match]))) if match.any() else None)

def summarize(data):
    groups=defaultdict(list)
    for r in data:
        for name in (r['event'],'D' if r['event'].startswith('D') else 'C'):
            for subset in ('total','overlap' if r['hit'] else 'clear'):
                groups[name,r['n'],subset].append(r)
    for (name,n,subset),seq in sorted(groups.items()):
        a,b,g=([r[key] for r in seq] for key in ('rear','front','gyro'))
        row=dict(group=name,n=n,condition=subset,count=len(seq),**consensus(a,b))
        f=(np.asarray(a)+b)*.5
        for tag,x in [('flow_imu',f),('gyro_imu',g),('flow_gyro',f-g)]:
            for p,key in zip([50,95,100],['median','p95','worst']):
                row[tag+'_'+key]=float(np.percentile(abs(np.asarray(x)),p))
        yield row

def peak(out):
    inputs=json.loads((out/'姿态核验.json').read_text())
    for name,h in {**inputs['inputs'],**inputs['outputs']}.items():require(sha(out/name)==h,'source')
    data=[];counts=[]
    base=read(out/'姿态窗.csv')
    for pref,tag in [('C','冻结'),('验证','验证')]:
        intervals=read(out/(pref+'时段.csv'))
        for event,meta in json.loads((out/(tag+'.json')).read_text())['cases'].items():
            t,w,q=source(event,meta)
            flags=cadence(t,w,q)
            records={int(r['rear_seq']):r for r in intervals if r['event']==event and r['state']=='ok'}
            for v in base:
                if v['event']!=event or v['ms']!='11' or int(v['n']) not in (10,30):continue
                i,n=int(v['rear_seq']),int(v['n'])
                marks=[]
                for c in ('rear','front'):
                    a=int(records[i][c+'_a'])+11*M
                    b=int(records[i+n-1][c+'_b'])+11*M
                    marks.append(int(touches(t,flags,a,b)))
                data.append(dict(event=event,rear_seq=i,n=n,hit=int(any(marks)),rear_hits=marks[0],
                    front_hits=marks[1],rear=float(v['rear_flow_yaw']),front=float(v['front_flow_yaw']),
                    gyro=float(v['gyro_yaw'])))
            seg=[r for r in intervals if r['event']==event and r['rear_a']]
            # A few orphan rows can be appended separately. Always use min and max.
            a=min(int(r['rear_a']) for r in seg);b=max(int(r['rear_b']) for r in seg)
            valid=flags[(t[:-1]>=a)&(t[1:]<=b)]
            counts.append(dict(event=event,a_ns=a,b_ns=b,short=int(sum(valid<0)),long=int(sum(valid>0))))
    files=[out/n for n in ('等效时长.csv','交集.csv','交集统计.csv')]
    save(files[0],counts);save(files[1],data);save(files[2],list(summarize(data)))
    put(out/'交集核验.json',dict(parent=sha(out/'姿态核验.json'),code=sha(Path(__file__)),
        plan=sha(HERE/'peak_plan.md'),tables={f.name:sha(f) for f in files}))
    print(counts)
if __name__=='__main__':peak(Path(sys.argv[1]))

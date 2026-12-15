"""Supplement locked after D1 diagnosis, before reading D2 frames."""
from s2r_handoff.optic_score import *
from bisect import bisect_right
from collections import defaultdict

def run(s,out,g):
    rows=read(out/(g+'视觉.csv'))
    z=read(signed(out.parent/'图像交付核对01','逐对预算.csv'))
    db=sqlite3.connect((s/'时间对齐/逐帧IMU.sqlite3').as_uri()+'?mode=ro&immutable=1',uri=True)
    lo,hi=RANGE[g]
    tmin=min(int(r['board_ns']) for r in rows)-20_000_000
    tmax=max(int(r['board_ns']) for r in rows)+350_000_000
    pkt=db.execute('select id,send_ns,host_rx_mono_ns,wz from imu where send_ns between ? and ? order by id',(tmin,tmax)).fetchall()
    ids,ts,hs,w=map(np.asarray,zip(*pkt));gyro=Gyro(ts,np.degrees(w))
    gaps=np.flatnonzero(np.diff(hs)>20_000_000)+1
    valid=np.asarray([int(r['admitted']) for r in read(out/(g+'双侧.csv'))])
    marks=[];pairs=defaultdict(list)
    for c in CAMS:
        records=[r for r in rows if r['camera']==c]
        t=np.array([int(r['board_ns'])for r in records]);p=unwrap([float(r['phase']) for r in records])
        v=np.array([float(r['flow']) for r in records])
        for j in range(1,len(t)):
            i=lo+j;row=z[i]
            now=int(row['ready_ns'])
            need(now>=int(records[j]['host_ns']) and int(row['seq'])==i,'frame')
            a=bisect_right(ts,t[j])-1
            b=bisect_right(hs,now)-1
            need(a<b<len(ts)-1 and hs[b]<=now<hs[b+1],'clock')
            target=ts[b]
            dt=target-t[j];need(dt>0,'stale')
            # This block is the predictor. It accesses no image after j.
            gyro_step=gyro.at(target)-gyro.at(t[j])
            prev=(v[j]-v[j-1])*dt/(t[j]-t[j-1])
            current=int(valid[j-1:j+1].all())
            fault=int(any(a<k<=b for k in gaps) or bool(row['bad']) or row['prior_strict']=='0' or int(row['faults_in_frame'])>0)
            base=dict(camera=c,seq=i,clock=now,gyro_last=ids[b],gyro_stamp=target,
                gyro_rx=hs[b],latest_age_ns=now-hs[b],delta_ns=dt,gyro_increment=gyro_step,flow_increment=prev,
                current=current,fault=fault,mode=mode(group(i+1,BOUND[g])))
            # No future frame can affect the predictor. Evaluate the chosen horizon only if covered.
            k=int(np.searchsorted(t,target))
            if k>=len(t):marks.append(dict(**base,supported=0));continue
            need(k>j and int(z[lo+k]['ready_ns'])>now,'invalid future target')
            alpha=(target-t[k-1])/(t[k]-t[k-1])
            x=blend(p[k-1],p[k],alpha)
            truth=wrap(x-p[j])
            local=v[k-1]*(1-alpha)+v[k]*alpha-v[j]
            m=dict(**base,supported=1,ref_ok=int(valid[k-1:k+1].all()),score_last=lo+k,score_rx=int(records[k]['host_ns']),
                  hold=-truth,constant=prev-truth,transport=gyro_step-truth,wrong=-gyro_step-truth,
                  local_hold=-local,local_constant=prev-local,local_transport=gyro_step-local)
            pairs[i].append(m);marks.append(m)
    for i,(x,y) in pairs.items():
        need(x['gyro_last']==y['gyro_last'],'shared moment')
        m=dict(camera='mean',seq=i,clock=x['clock'],gyro_last=x['gyro_last'],gyro_stamp=x['gyro_stamp'],
               mode=x['mode'],current=x['current'],supported=1,fault=max(x['fault'],y['fault']),ref_ok=min(x['ref_ok'],y['ref_ok']))
        for k in ['hold','constant','transport','wrong','local_hold','local_constant','local_transport']:m[k]=(x[k]+y[k])/2
        marks.append(m)
    stats=[]
    for cam in (*CAMS,'mean'):
        for useful in ('all','current','supported'):
            for kind in ('all','body','edge','other'):
                u=[r for r in marks if r['camera']==cam and r['supported'] and kind in (r['mode'],'all')
                   and (useful=='all' or r['current'] and not r['fault'] and (useful=='current' or r['ref_ok']))]
                if not u:continue
                for m in ['hold','constant','transport','wrong','local_hold','local_constant','local_transport']:
                    stats.append(dict(camera=cam,scope=useful,mode=kind,method=m,**scores(u,m)))
    write(out/(g+'交付复验.csv'),marks);write(out/(g+'交付分组.csv'),stats)
    print(g,{k:sum(int(r.get(k,0)) for r in marks if r['camera']=='video0') for k in ('supported','fault','current')})
    print('median horizon ns',np.median([r['delta_ns'] for r in marks if r['camera']!='mean']))
    for r in stats:
        if r['camera']=='mean' and r['scope']=='all':print(r['mode'],r['method'],r['n'],round(r['rmse'],4))
def lockfile(out):
    p=Path(__file__)
    return {a.name:digest(a) for a in (p,p.with_name('release_plan.md'),out/'冻结.json',out/'D1交付复验.csv',out/'D1交付分组.csv')}
if __name__=='__main__':
    s,out,g=sys.argv[1:];out=Path(out)
    if g=='D2':need(lockfile(out)==json.loads((out/'补充冻结.json').read_text())['proof'],'changed')
    run(Path(s),out,g)
    if g=='D1':dump(out/'补充冻结.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),proof=lockfile(out)))

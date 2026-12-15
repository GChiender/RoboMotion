"""Physical records only. Separate MIT heart, field updates, SE2 requests and mode epochs."""
from pathlib import Path
import csv,gzip,hashlib,json
import numpy as np

MS=1_000_000
AXES=[a+'_'+b+'_joint' for a in ['FL','RL','FR','RR'] for b in ['hip','thigh','calf','foot']]
TARGET=['position','velocity','effort','stiffness','damping','max_effort','heart']
STATE=['position','velocity','effort','motor_temp','pcb_temp','state_num','err_num','heart']
C=('CL2','CL3','CR1','CR2')
D=('D1L','D1R','D2L','D2R')
HERE=Path(__file__).resolve().parent
TESTS=HERE.parents[2]/'unit_tests/task_p30w_s2r_clock/edge'


def need(ok,msg):
    if not ok:raise ValueError(msg)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def write(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False,default=lambda a:a.item())
        f.write('\n')


def residual(v,t0,period):
    need(v.dtype==np.int64 and isinstance(t0,(int,np.integer)),'require signed integer board ns')
    half=period*MS//2
    return (v-int(t0)-1_500_000+half)%(2*half)-half


def transitions(x):
    """Fields are q,dq,feedforward,kp,kd,limit. Exclude heart even when it changes."""
    v=x[:,:,:6]
    c=np.diff(v,axis=0,prepend=v[:1])!=0
    axis=np.where(np.arange(16)%4==3,c[:,:,1],c[:,:,0])
    return c.any(2),axis


def quality(t,y):
    dt=np.diff(t)
    need(y.shape==(len(t),16) and len(t)>1 and min(dt)>0,'bad target timing')
    need(np.all(y==y[:,:1]) and np.all((y%1==0)&(y>=0)&(y<200)),'not a common modulo-200 count')
    h=np.diff(y[:,0])%200
    return dict(rows=len(t),heartbeat_skips=int(sum(h!=1)),rollovers=int(sum(np.diff(y[:,0])<0)),
                board_gaps=int(sum(dt>4*MS)),dt_min_ms=min(dt)/MS,dt_max_ms=max(dt)/MS,
                dt_median_ms=np.median(dt)/MS)


def walks(x):
    kd=x[:,3::4,4]
    need(np.all(kd==kd[:,:1]) and set(np.unique(kd))=={3.,5.},'ambiguous wheel damping')
    edges=np.flatnonzero(np.diff(kd[:,0]))+1
    need(kd[0,0]==kd[-1,0]==5. and len(edges)%2==0,'truncated mode')
    return list(zip(edges[::2],edges[1::2]))


def eligible(t,changes):
    """Require strict prior field hold, no other active joint in [t-30,t+20) ms."""
    lo=t.searchsorted(t-30*MS)
    hi=t.searchsorted(t+20*MS)
    counts=np.vstack([np.zeros((1,16),int),changes.cumsum(0)])
    quiet=(counts[lo]==counts[:-1])&(t[:,None]-t[0]>=30*MS)
    gaps=np.r_[0,np.cumsum(np.diff(t)>4*MS)]
    safe=(t+20*MS<=t[-1])&(gaps[hi-1]==gaps[np.maximum(0,lo-1)])
    local=counts[hi]-counts[lo]
    alone=(local.sum(1)[:,None]==local)&changes&safe[:,None]&quiet
    return quiet,alone


def load(inputs):
    raw,old,folder,archive,index=inputs
    items=json.loads(archive.read_text())['data']
    prior=json.loads(index.read_text())
    proofs={v['file'].split('_')[0]:v['proof'] for v in prior}
    files=[archive,index]
    groups=[]
    for key in ('D',*C):
        d=key=='D'
        path=raw if d else old/items[key]['source']
        files.append(path)
        digest=sha(path)
        for name in D if d else [key]:
            need(items[name]['source_sha256']==digest==proofs[name[:2] if d else name]['raw'],'changed data')
        with np.load(path,allow_pickle=False) as z:
            need(list(z['joint_names'])==AXES and list(z['target_fields'])==TARGET,'input schema')
            if d:
                need(list(z['state_fields'])==STATE and list(z['cmd_fields'])[:3]==['x','y','yaw'],'schema D')
                window={k:z[k] for k in ('joint_names','target_fields','target','state_fields','state')}
                for k in ('state','target'):
                    window[k+'_send_ns']=z[k+'_board_ns']
                    window[k+'_mono_ns']=z[k+'_host_mono_ns']
                u=z['cmd_board_ns'];cmd=z['cmd']
                spans=list(zip(D,z['turn_command_board_ns']))
            else:
                meta=path.with_suffix('.json')
                files.append(meta)
                proof=json.loads(meta.read_text())
                p=proof['trial']
                need(p['device']=='P30W-C0-HW0D3' and proof['session']=='C' and
                     p['execution_status']=='aborted' and proof['native_sha256']==digest,'not a C record')
                window=dict(state=np.stack([z[k] for k in ('q','dq','tau',*STATE[3:])],axis=2),
                    joint_names=z['joint_names'],state_fields=np.array(STATE),target_fields=z['target_fields'],
                    state_send_ns=z['send_ns'],state_mono_ns=z['mono_ns'],target=z['raw_target'],
                    target_send_ns=z['raw_target_send_ns'],target_mono_ns=z['raw_target_mono_ns'])
                arb=folder/path.stem/'data/arbitrated_se2.jsonl.gz'
                files.append(arb)
                need(sha(arb)==proofs[key]['cmd'],'changed SE2')
                with gzip.open(arb) as f:packets=list(map(json.loads,f))
                u=np.array([p['send_time_ns'] for p in packets],np.int64)
                cmd=np.array([[p[c] for c in ('x','y','yaw')] for p in packets])
                nz=np.flatnonzero(cmd[:,2]!=0)
                need(not cmd[:,:2].any() and (np.diff(nz)==1).all() and np.allclose(abs(cmd[nz,2]),.18),'old command')
                spans=[(key,(u[nz[0]],u[nz[-1]+1]))]
        need(np.all(np.diff(u)>0),'SE2 clock')
        for name,(a,b) in spans:
            i,j=u.searchsorted([a,b])
            need(u[i]==a and u[j]==b and cmd[i-1,2]==cmd[j,2]==0 and
                 np.all(cmd[i:j,2]*(1 if 'L' in name else -1)>0),'command episode')
        for channel in ('state','target'):
            need(np.isfinite(window[channel]).all() and np.diff(window[channel+'_send_ns']).min()>0,'stream')
        window.update(se2_ns=u,se2=cmd)
        groups.append((key,window,spans))
    return groups,files


def phase_row(group,name,window,t,origin,indices):
    ids=np.asarray(indices)
    stamps=t[ids]
    need(len(ids)>=2,'empty phase support')
    diff=np.diff(stamps)
    out=dict(source=group,turn=name,scope=window,origin_ns=origin,start_ns=stamps[0],last_ns=stamps[-1],
             count=len(ids),regular_20ms=sum(abs(diff-20*MS)<=MS//2),min_period_ms=min(diff)/MS,
             max_period_ms=max(diff)/MS,median_period_ms=np.median(diff)/MS)
    for k in (10,20):
        v=residual(stamps,origin,k)/MS
        a=np.abs(v)
        out.update({f'{metric}_{k}ms':value for metric,value in dict(median=np.median(v),
            p95_abs=np.quantile(a,.95),max_abs=max(a),outside_half=sum(a>.5),
            outside_quarter=sum(a>.25),odd_phase=sum(a>5.)).items()})
    return out


def clocks(group,raw,spans):
    t=raw['target_send_ns'];x=raw['target']
    st=raw['state_send_ns'];s=raw['state']
    first=spans[0][1][0]
    all_fields,axis=transitions(x)
    all_updates=np.flatnonzero(all_fields.any(1))
    updates=np.flatnonzero(axis.any(1))
    info=dict(source=group,**quality(t,x[:,:,6]),physical_updates=len(all_updates),qdq_updates=len(updates),
              unchanged=len(t)-1-len(all_updates),status_frames=len(st),
              status_heart_values=','.join(str(v) for v in np.unique(s[:,:,7])),
              status_invalid=int(np.sum(np.any((s[:,:,5]!=4096)|(s[:,:,6]!=0),axis=1))))
    exceptions=[]
    for k in ['state','target']:
        a=raw[k+'_send_ns'];h=raw[k+'_mono_ns']
        dt=np.diff(a);dm=np.diff(h)
        info.update({k+'_host20':int(sum(dm>20*MS)),k+'_board4':int(sum(dt>4*MS))})
        for j in np.flatnonzero((dt>4*MS)|(dm>20*MS)|(dm<0)|(dt<MS//2)):
            exceptions.append(dict(source=group,channel=k,before_ns=a[j],after_ns=a[j+1],
                first_request_offset_ms=(a[j]-first)/MS,delta_board_ms=dt[j]/MS,delta_host_ms=dm[j]/MS,
                heart_from=raw[k][j,0,-1],heart_to=raw[k][j+1,0,-1]))
    rows=[phase_row(group,'','archive_all_fields',t,first,all_updates),
          phase_row(group,'','archive_qdq',t,first,updates)]
    times=walks(x)
    modes=[]
    trace=[]
    names={}
    for name,(a,b) in spans:
        chosen=[(i,j) for i,j in times if a<=t[i]<b]
        need(len(chosen)==1,'mode')
        i,j=chosen[0]
        modes.append((name,a,b,i,j))
        for key,left,right,which in [('SE2_all_fields',a,b,all_updates),('SE2_qdq',a,b,updates),
                  ('walking_qdq',t[i],t[j],updates),('central_qdq',a+1000*MS,b-1000*MS,updates)]:
            ids=which[(t[which]>=left)&(t[which]<right)]
            rows.append(phase_row(group,name,key,t,a,ids))
        for r in all_updates[(t[all_updates]>=a)&(t[all_updates]<max(t[j],b))]:
            names[r]=(name,a)
    for r in all_updates:
        name,a=names.get(r,('',first))
        trace.append(dict(source=group,turn=name,board_ns=t[r],row=r,heart=x[r,0,6],
           active_axes=sum(axis[r]),changed_axes=sum(all_fields[r]),wheel_kd=x[r,3,4],
           origin_ns=a,offset_ms=(t[r]-a)/MS,r10_ns=residual(t[r:r+1],a,10)[0],
           r20_ns=residual(t[r:r+1],a,20)[0]))
    return info,exceptions,rows,modes,trace

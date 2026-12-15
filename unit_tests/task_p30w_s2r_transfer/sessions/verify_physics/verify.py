"""Independent archive checks; no imports from the robot or simulator."""
import csv
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

ROOT=Path(sys.argv[1])
BASE=ROOT/'跨场原片'
MS=10**6
ORG='原指令起坐'
INIT='起点姿态'
LEGS=np.arange(16)%4!=3


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rms(a):
    return np.sqrt((a*a).mean(0))


def check(ok,*msg):
    if not ok:raise ValueError(*msg)


def near(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-9)


def gravity(q):
    # Inverse-rotate vertical using a unit quaternion written [x,y,z,w].
    q=q/np.linalg.norm(q,axis=1,keepdims=True)
    v=-q[:,:3]
    z=np.array([0.,0.,1.])
    return z+2*np.cross(v,q[:,3:]*z+np.cross(v,z))


def interval(t,edge,val,stop):
    k=int(t.searchsorted(val['first_feedback_ns']))
    check(1<=k and k+2<len(t) and t[k]==val['first_feedback_ns'] and
          t[k+2]==val['confirmation_ns'] and t[k+2]<stop,'sample date')
    bracket=[max(0,int(t[k-1])-edge),int(t[k])-edge]
    near(np.array(bracket)/MS,val['interval_ms'])
    near(bracket[-1]/MS,val['delay_ms'])
    return bracket


def real_crossing(d,j,edge,val,stop):
    t=d['state_board_ns']
    y=d['state'][:,j,:2]
    mask=(t>=edge-30*MS)&(t<edge)
    base=y[mask]
    med=np.median(base,axis=0)
    limit=np.maximum(6*1.4826*np.median(abs(base-med),axis=0),[.0015,.02])
    near(limit,[val['q_threshold_rad'],val['dq_threshold_rad_s']])
    i=d['target_board_ns'].searchsorted(edge)
    q,v,ff,kp,kd,cap=d['target'][i-1:i+1,j,:6].T
    effort=np.clip(ff+kp*(q-base[-1,0])+kd*(v-med[1]),-cap,cap)
    jump=effort[1]-effort[0]
    near(jump,val['command_effort_change_nm_at_baseline'])
    post=(t>=edge)&(t<stop)
    sign=np.sign(jump)
    hit=(y[post]-med)*sign>=limit
    s=np.argwhere(hit[2:] & hit[1:-1] & hit[:-2])
    check(len(s)>0 and t[post][s[0,0]]==val['first_feedback_ns']
          and ('q','dq')[s[0,1]]==val['channel'],'first crossing')


def edge_check(d,entry,j,a,b):
    check(entry['joint']==d['joint_names'][j] and entry['command_ns'] in (None,a),'edge stamp')
    r,s=entry['real'],entry['sim']
    key='command_effort_change_nm_at_baseline'
    estimated=[z['status']=='estimated' for z in (r,s)]
    for z,good in zip((r,s),estimated):
        if good:
            check(entry['command_ns']==a and j%4!=3,'ineligible')
            interval(d['state_board_ns'],a,z,b)
    if estimated[0]:real_crossing(d,j,a,r,b)
    pair=entry['pair']
    expected=all(estimated) and r[key]*s[key]>0 and r['channel']==s['channel']
    check(bool(pair)==expected,'pair status')
    if pair:
        lo,hi=interval(d['state_board_ns'],a,r,b)
        l,h=interval(d['state_board_ns'],a,s,b)
        near((hi-h)/MS,pair['real_minus_sim_ms'])
        near([(lo-h)/MS,(hi-l)/MS],pair['bracket_ms'])
        check(pair['sample_within_4ms']==(abs(hi-h)<=4*MS) and
              pair['interval_within_4ms']==(max(abs(lo-h),abs(hi-l))<=4*MS),'interval')
    return bool(pair)


def windows(d,name,group):
    tc=d['target_board_ns']
    a,b=map(int,(d['start_ns'],d['end_ns']))
    out={}
    if name=='A0':
        pos=d['target'][:,LEGS,0]
        idx=np.flatnonzero(np.all(abs(pos-np.tile([0,.8,-1.5],4))<1e-10,axis=1)&(tc>=a)&(tc<b))
        check(len(idx) and np.max(np.diff(idx))==1,'stand')
        start,sit=map(int,tc[[idx[0],idx[-1]+1]])
        if group==ORG:
            out.update(rise=(a,start),hold=(start,sit))
        a=sit
    out.update(sit=(a,b),release=(b,b+300*MS))
    return out


def compare(d,v,row,group,refs):
    name=row['segment']
    parts=windows(d,name,group)
    anchor=next(iter(parts.values()))[0]
    until=parts['release'][1]
    check(int(v['anchor_ns'])==anchor,'anchor')
    clocks={}
    for k in ('state','imu'):
        t=d[k+'_board_ns']
        mask=(t>=anchor)&(t<until)
        actual=v[k+'_ns']+anchor
        np.testing.assert_array_equal(t[mask],actual)
        clocks[k]=actual
        if k=='state':
            np.testing.assert_array_equal(v['real_q'],d[k][mask][:,LEGS,0])
            np.testing.assert_array_equal(v['real_wheel'],d[k][mask][:,~LEGS,1])
        else:
            np.testing.assert_array_equal(v['real_gyro'],d[k][mask,3:6])
            np.testing.assert_array_equal(v['real_quat'],d[k][mask,6:10])
    p=row['proof']
    t0=int(v['sim_board_ns'][0])
    check(t0==p['init_ns'] and p['stop_ns']==until-1==v['sim_board_ns'][-1],'simulation window')
    dt=np.diff(v['sim_board_ns'])
    check(np.min(dt)>0 and np.max(dt)<=500000 and anchor-100*MS<=t0<anchor,'integration')
    clocks0={}
    for k,limit in [('state',4),('imu',10),('target',4)]:
        raw=d[k+'_board_ns']
        i=raw.searchsorted(t0,side='right')-1
        cut=slice(i,raw.searchsorted(until))
        dt=np.diff(raw[cut])
        dh=np.diff(d[k+'_host_ns'][cut])
        clocks0[k]=int(d[k+'_host_ns'][i])
        check(t0-raw[i]==p['ages_ns'][k],'starting age')
        check(dt.min()>0 and dt.max()<=limit*MS and dh.min()>0 and dh.max()<=20*MS,'gaps')
        check(dh.max()/MS==p['streams'][k]['max_host_ms'],'host max')
    check(clocks0['state']>max(clocks0['imu'],clocks0['target']),'future packet')
    tc=d['target_board_ns']
    cut=slice(tc.searchsorted(t0-4*MS,side='right')-1,tc.searchsorted(until))
    np.testing.assert_array_equal(v['cmd_board_ns'],tc[cut])
    np.testing.assert_array_equal(v['command'],d['target'][cut,:,:6])
    check(hashlib.sha256(tc[cut].tobytes()+d['target'][cut,:,:6].tobytes()).hexdigest()==p['command_sha256'],'hash')
    if group==INIT:
        pre=row['pre']
        check(pre['last_rx_ns']<clocks0['state'] and pre['until_ns']<=t0,'future alignment')
        R=v['sensor_to_body']
        near(R@R.T,np.eye(3))
        near(np.linalg.det(R),1.)
        ref={'B6_only':refs,'nominal':np.eye(3),'local':pre['sensor_to_body']}[row['model']]
        near(R,ref)
    gr,gs=map(gravity,(v['real_quat'],v['sim_quat']))
    deg=np.degrees(np.arctan2(np.linalg.norm(np.cross(gr,gs),axis=1),np.sum(gr*gs,axis=1)))
    near(deg,v['gravity_error_deg'])
    check(set(parts)==set(row['scores'])==set(row['edges']),'phases')
    result=[]
    for part,(a,b) in parts.items():
        q=row['scores'][part]
        check((q['start_ns'],q['stop_ns'])==(a,b),'phase')
        state,imu=[(clocks[k]>=a)&(clocks[k]<b) for k in ('state','imu')]
        check((state.sum(),imu.sum())==(q['n_state'],q['n_imu']),'count')
        leg=rms((v['real_q']-v['sim_q'])[state])
        wheel=rms((v['real_wheel']-v['sim_wheel'])[state])
        omega=rms((v['real_gyro']-v['sim_gyro'])[imu])
        near(leg,q['leg_rad'])
        near(wheel,q['wheel_rad_s'])
        near(omega,q['gyro_rad_s'])
        near(rms(deg[imu]),q['gravity_rmse_deg'])
        near(deg[imu].max(),q['gravity_max_deg'])
        n=int(np.sum(leg<=.02)+np.sum(wheel<=.15))
        passed=bool(n==16 and omega.max()<=.05 and rms(deg[imu])<=1 and deg[imu].max()<=3)
        check(q['passed_axes']==n and q['passed']==passed,'gates')
        edges=row['edges'][part]
        check(len(edges)==16,'edge count')
        check(len(set(e['joint'] for e in edges))==16,'duplicate edge')
        flags=[edge_check(d,e,d['joint_names'].tolist().index(e['joint']),a,b) for e in edges]
        result.append(dict(segment=name,model=row['model'],phase=part,passed=passed,axes=n,
            worst_leg=max(leg),worst_wheel=max(wheel),worst_gyro=max(omega),gravity=rms(deg[imu]),
            n_pairs=sum(flags),points=sum(e['pair']['sample_within_4ms'] for e in edges if e['pair']),
            full=sum(e['pair']['interval_within_4ms'] for e in edges if e['pair'])))
    return result


def csv_rows(path):
    with path.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    keyed={(r['segment'],r['model'],r['phase'],r['joint']):r for r in rows}
    check(len(rows)==len(keyed),'duplicate CSV row')
    return keyed


def main(out):
    manifest=read(BASE/'sessions.json')
    refs=read(ROOT/INIT/'frozen.json')['window']['sensor_to_body']
    sources={}
    seen={}
    allrows=[]
    stats=Counter()
    for group,tags in [(ORG,('factory','delay','sr8','ref_j')),(INIT,('nominal','B6_only','local'))]:
        root=ROOT/group
        summary=read(root/'summary.json')
        legs=csv_rows(root/'分段逐轴.csv')
        edges=csv_rows(root/'边沿时延.csv')
        check(len(summary)==len(tags)*5,'summary count')
        for name,case in manifest['cases'].items():
            file=BASE/(name+'.npz')
            check(digest(file)==case['sha256'],'changed source')
            with np.load(file,allow_pickle=False) as data:d=dict(data)
            for tag in tags:
                key=name+'_'+tag
                record=root/(key+'.json')
                row=read(record)
                check({k:v for k,v in row.items() if k!='edges'} in summary and
                      row['trace']==key+'.npz' and (row['segment'],row['model'])==(name,tag),'mixed trial')
                trace=root/row['trace']
                for f in (record,trace):sources[str(f.relative_to(ROOT))]=digest(f)
                with np.load(trace,allow_pickle=False) as data:
                    checks=compare(d,dict(data),row,group,refs)
                for r in checks:
                    allrows.append(dict(group=group,**r))
                    part=r['phase']
                    for e in row['edges'][part]:
                        j=d['joint_names'].tolist().index(e['joint'])
                        rid=(name,tag,part,e['joint'])
                        score=legs.pop(rid)
                        axis=3*(j//4)+j%4 if j%4!=3 else j//4
                        value=row['scores'][part]['leg_rad' if j%4!=3 else 'wheel_rad_s'][axis]
                        lim=.02 if j%4!=3 else .15
                        check(float(score['rmse'])==value and float(score['limit'])==lim
                              and score['passed']==str(value<=lim),'csv scores')
                        link=edges.pop(rid)
                        for k in ['real','sim']:
                            check(link[k+'_status']==e[k]['status'],'csv status')
                            check(link[k+'_ms']==('' if e[k].get('delay_ms') is None else str(e[k]['delay_ms'])),'csv delay')
                        for k in ('sample_within_4ms','interval_within_4ms','bracket_ms','real_minus_sim_ms'):
                            check(link[k]==str((e['pair'] or {}).get(k,'')),'csv brackets')
                        if e['real']['status']=='estimated':
                            check(part=='release','unsupported active onset')
                            unique=(name,e['command_ns'],e['joint'])
                            check(seen.setdefault(unique,e['real'])==e['real'],'different measurement')
                        if e['pair']:
                            stats[group]+=1
        check(not edges and not legs,'csv extras')
    table=dict(n_runs=len(sources)//2,phases=len(allrows),cells=16*len(allrows),
               unique_measured_release_edges=len(seen),unique_joints=sorted(set(k[2] for k in seen)),
               by_segment=dict(Counter(k[0] for k in seen)),model_pairs=dict(stats),
               active_pairs=0,proof_sha256=digest(BASE/'sessions.json'),sources=sources)
    print({k:v for k,v in table.items() if k!='sources'})
    for r in allrows:
        if r['segment'] in ('D27','C79') and r['model'] in ('local','B6_only','ref_j'):print(r)
    with (out/'results.json').open('w') as f:json.dump(table,f,indent=2,ensure_ascii=False)
    with (out/'scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(allrows[0]))
        writer.writeheader()
        writer.writerows(allrows)


if __name__=='__main__':main(Path(__file__).parent)

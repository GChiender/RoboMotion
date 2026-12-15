"""Independent release-only detector for P30W archives. No simulator or SDK import."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import sys
import numpy as np

MS=1_000_000
FLOOR=np.array([.0015,.02])
SIGN='command_effort_change_nm_at_baseline'
NAMES=[f'{leg}_{part}_joint' for leg in ('FL','RL','FR','RR') for part in ('hip','thigh','calf','foot')]


def require(ok,*info):
    if not ok:raise ValueError(*info)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    with np.load(p,allow_pickle=False) as f:return dict(f)


def read(p):return json.loads(p.read_bytes())


def detect(t,y,a,cmd):
    """Specialized to a single quiet, sustained step; enforced separately by caller."""
    hit=int(t.searchsorted(a))
    first=int(t.searchsorted(a-30*MS))
    baseline=y[first:hit]
    require(len(baseline)>=6 and t[first]<=a-26*MS,'short baseline')
    v=np.median(baseline,axis=0)
    noise=np.median(abs(baseline-v),axis=0)*6*1.4826
    lim=np.maximum(FLOOR,noise)
    q,dq,ff,kp,kd,cap=cmd.T
    saturated=np.clip(ff+kp*(q-baseline[-1,0])+kd*(dq-v[1]),-cap,cap)
    step=float(saturated[1]-saturated[0])
    doc=dict(q_threshold_rad=lim[0],dq_threshold_rad_s=lim[1],baseline_samples=len(baseline),
             command_effort_change_nm_at_baseline=step)
    if abs(step)<=1e-9:return dict(doc,status='no_effective_change')
    mid=len(baseline)//2
    moving=abs(baseline[:,1])>lim[1]
    drift=np.median(baseline[mid:,0])-np.median(baseline[:mid,0])
    times=(t[first:hit]-a)*1e-9
    delta=np.median(times[mid:])-np.median(times[:mid])
    speed=max(abs(v[1]),abs(drift)/delta)
    ongoing=(abs(drift-delta*v[1])<=abs(delta*v[1])/2 and
             speed*((int(t[-1])-a)*1e-9-np.median(times))>=FLOOR[0])
    if np.any(moving[1:]&moving[:-1]) or abs(drift)>FLOOR[0] or ongoing:
        return dict(doc,status='preexisting_motion')
    signed=(y[hit:]-v)*np.sign(step)
    # First run of three events in each signed direction and observable.
    above=np.lib.stride_tricks.sliding_window_view(signed,3,axis=0)
    good=np.argwhere(np.min(above,axis=-1)>=lim)
    opp=np.argwhere(np.max(above,axis=-1)<=-lim)
    if not len(opp) and not len(good):return dict(doc,status='truncated')
    if not len(good) or (len(opp) and opp[0,0]<good[0,0]+3):
        return dict(doc,status='opposite_motion')
    i,j=map(int,good[0])
    if not i and (baseline[-1,j]-v[j])*np.sign(step)>=lim[j]:
        return dict(doc,status='preexisting_motion')
    k=i+hit
    lo,hi=max(0,int(t[k-1])-a),int(t[k])-a
    return dict(doc,status='estimated',channel=['q','dq'][j],first_feedback_ns=int(t[k]),
                confirmation_ns=int(t[k+2]),delay_ms=hi/MS,interval_ms=[lo/MS,hi/MS])


def pair(r,s):
    if r['status']!='estimated' or s['status']!='estimated':return None
    if r['channel']!=s['channel'] or r[SIGN]*s[SIGN]<=0:return None
    a,b,c,d=[round(q*MS) for q in r['interval_ms']+s['interval_ms']]
    lo,hi=a-d,b-c
    return dict(real_minus_sim_ms=(b-d)/MS,bracket_ms=[lo/MS,hi/MS],
                sample_within_4ms=abs(b-d)<=4*MS,interval_within_4ms=max(abs(lo),abs(hi))<=4*MS)


def compare(x,y):
    for k,v in x.items():
        if isinstance(v,(float,list,np.floating)):np.testing.assert_allclose(v,y[k],atol=1e-10,rtol=0)
        else:require(v==y[k],k,v,y[k])


def sample(st,target,m):
    require(m.shape==(len(st),16) and np.isfinite(m).all(),'invalid simulation array')
    require(st[0]<=target[0] and st[-1]>=target[-1],'extrapolation')
    # Subtract epoch before float conversion. No wall-clock differences.
    return np.column_stack([np.interp(target-st[0],st-st[0],c) for c in m.T])


def verify_input(d,a):
    require(d['joint_names'].tolist()==NAMES and int(d['end_ns'])==a,'identity')
    for k in ('target','state'):
        t=d[k+'_board_ns']
        ix=(t>=a-40*MS)&(t<a+300*MS)
        for stamp,limit in [('board_ns',4),('host_mono_ns',20)]:
            gap=np.diff(d[k+'_'+stamp][ix])
            require(min(gap)>0 and max(gap)<=limit*MS,'timing gap')
    tx=d['target_board_ns']
    edges=d['target'][:,:,:6]
    k=tx.searchsorted(a)
    require(tx[k]==a,'missing release')
    active=tx.searchsorted(a+300*MS)
    leg=np.arange(16)%4!=3
    require((edges[k-1,leg,3]==500).all() and (edges[k:active,:,1:4]==0).all(),'not passive')
    # With a constant post-release MIT command no competing event can truncate the test.
    eligible=[]
    for j in range(16):
        changed=np.flatnonzero(np.any(abs(np.diff(edges[:k+1,j],axis=0))>1e-9,axis=1))+1
        if not leg[j] or not len(changed) or changed[-1]!=k:continue
        if len(changed)>1 and a-tx[changed[-2]]<30*MS:continue
        require(np.max(abs(edges[k:active,j]-edges[k,j]))<=1e-9,'new pulse')
        eligible.append(j)
    return eligible,edges[k-1:k+1]


def check_row(root,info,manifest,table):
    source=root/'积分样本'/info['file']
    stem=source.stem
    name,tag=stem.split('_')
    archive=root/'卸力接触'/(stem+'.json')
    source_data=root/'跨场原片'/(name+'.npz')
    require(sha(source)==info['sha256'] and sha(archive)==info['source'] and
            sha(source_data)==manifest['cases'][name]['sha256'],'fingerprints')
    traced=load(source)
    d=load(source_data)
    a=int(traced['release_ns'])
    end=a+300*MS
    eligible,cmd=verify_input(d,a)
    record=read(archive)
    require(record['params']==info['solref'] and record['segment']==name and record['model']==tag,
            'incorrect reference')
    require(traced['joint_names'].tolist()==NAMES and traced['target_fields'].tolist()==d['target_fields'].tolist()
            and info['urdf_sha256']==manifest['urdf_sha256'],'layout')
    t=traced['t_ns']
    require(len(t)==info['samples'] and t[0]==record['proof']['init_ns'] and t[-1]==end-1
            and np.min(np.diff(t))>0 and np.max(np.diff(t))<=500000,'integration clock')
    history=d['target_board_ns']
    clip=slice(history.searchsorted(t[0]-4*MS,side='right')-1,history.searchsorted(end))
    stamps=history[clip]
    ctrl=d['target'][clip,:,:6]
    require(hashlib.sha256(stamps.tobytes()+ctrl.tobytes()).hexdigest()==info['command_sha256'],'MIT sequence')
    np.testing.assert_array_equal(traced['cmd_board_ns'],stamps)
    np.testing.assert_array_equal(traced['command'],ctrl)
    effective=stamps.searchsorted(t[:,None]-traced['lag_ns'],side='right')-1
    np.testing.assert_array_equal(traced['effective_command_index'],effective)
    win=(d['state_board_ns']>=t[0])&(d['state_board_ns']<end)
    clock=d['state_board_ns'][win]
    obs=d['state'][win,:,:2]
    sim=np.stack([sample(t,clock,traced[key]) for key in ['q','dq']],axis=-1)
    saved=load(archive.with_suffix('.npz'))
    np.testing.assert_array_equal(t,saved['sim_board_ns'])
    m=clock>=saved['anchor_ns']
    np.testing.assert_array_equal(clock[m],saved['state_ns']+saved['anchor_ns'])
    np.testing.assert_allclose(sim[m][:,np.arange(16)%4!=3,0],saved['sim_q'],atol=1e-11,rtol=0)
    np.testing.assert_allclose(sim[m][:,3::4,1],saved['sim_wheel'],atol=1e-11,rtol=0)
    rows=[]
    for ref in record['edges']['release']:
        joint=ref['joint']
        j=NAMES.index(joint)
        csvrow=table.pop((name,tag,joint))
        valid=j in eligible
        require(ref['command_ns']==(a if valid else None) and
                csvrow['command_ns']==(str(a) if valid else ''),'release edge')
        row=dict(segment=name,model=tag,joint=joint,release_ns=a)
        findings=[]
        for side,p in [('real',obs),('sim',sim)]:
            v=detect(clock,p[:,j,:],a,cmd[:,j]) if valid else dict(status='no_eligible_edge_at_boundary')
            findings.append(v)
            compare(v,ref[side])
            require(csvrow[side+'_status']==v['status'] and
                    csvrow[side+'_ms']==str(v.get('delay_ms','')),'CSV trace')
            for key in ('status','channel','first_feedback_ns','confirmation_ns','interval_ms','delay_ms'):
                row[side+'_'+key]=v.get(key)
        alignment=pair(*findings)
        require(bool(alignment)==bool(ref['pair']),'pair owner')
        if alignment:compare(alignment,ref['pair'])
        for key in ('real_minus_sim_ms','bracket_ms','sample_within_4ms','interval_within_4ms'):
            row[key]=(alignment or {}).get(key)
            if row[key] is None:require(not csvrow[key],'false pair')
            elif type(row[key]) is bool:require(csvrow[key]==str(row[key]),'CSV limit')
            else:np.testing.assert_allclose(json.loads(csvrow[key]),row[key],rtol=0,atol=1e-10)
        rows.append(row)
    require(len(rows)==16,'missing axes')
    return rows


def run(root):
    out=Path(__file__).parent
    source=root/'积分样本/samples.json'
    cases=read(source)['rows']
    manifest=read(root/'跨场原片/sessions.json')
    csvpath=root/'卸力接触/边沿时延.csv'
    with csvpath.open(encoding='utf-8-sig') as f:
        allrows=[r for r in csv.DictReader(f) if r['phase']=='release']
    table={(r['segment'],r['model'],r['joint']):r for r in allrows}
    require(len(allrows)==len(table)==160 and len(cases)==10,'coverage')
    results=[]
    for info in cases:
        results.extend(check_row(root,info,manifest,table))
    require(not table,'unmatched CSV entries')
    stats={}
    for name in manifest['cases']:
        for tag in ('baseline','fit'):
            items=[r for r in results if r['segment']==name and r['model']==tag]
            matched=[r for r in items if r['real_minus_sim_ms'] is not None]
            stats[name+'_'+tag]=dict(real=sum(r['real_status']=='estimated' for r in items),
                sim=sum(r['sim_status']=='estimated' for r in items),pairs=len(matched),
                points=sum(r['sample_within_4ms'] for r in matched),
                intervals=sum(r['interval_within_4ms'] for r in matched))
    info=dict(samples=sum(r['samples'] for r in cases),rows=len(results),pairs=sum(q['pairs'] for q in stats.values()),
              unique_real=len({(r['segment'],r['joint']) for r in results if r['real_status']=='estimated'}),
              cases=stats,manifest_sha256=sha(source),csv_sha256=sha(csvpath),code_sha256=sha(Path(__file__)))
    print(json.dumps(info,indent=2))
    with (out/'results.json').open('w') as fp:json.dump(info,fp,indent=2)
    with (out/'release.csv').open('w',newline='') as fp:
        output=csv.DictWriter(fp,fieldnames=results[0].keys())
        output.writeheader()
        output.writerows(results)


if __name__=='__main__':run(Path(sys.argv[1]))

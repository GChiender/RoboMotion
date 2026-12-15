"""Independent repeat of native P30W release checks with a 12 ms command prehistory."""
import sys
from pathlib import Path
import json
import hashlib
import csv
import numpy as np
OUT=Path(__file__).parent
sys.path.insert(0,str(OUT.parent/'native_check'))
from check import detect, pair, compare, verify_input, sample, load, read, require, sha, NAMES, MS

FRONT=[2,10]
TRAIN=['A0','B6']
TEST=['C79','C184','D27']


def one(root,table,name,ms,d,recorded):
    stem=name+'_lag'+str(ms)
    folder=root/'等效滞后'
    f=folder/(stem+'.npz')
    j=f.with_suffix('.json')
    a=load(f)
    proof=read(j)
    require(proof['segment']==name and proof['ms']==ms and proof['model']=='lag'+str(ms),'mixed settings')
    start=int(a['release_ns'])
    eligible,cmd=verify_input(d,start)
    require(a['joint_names'].tolist()==NAMES and a['target_fields'].tolist()==d['target_fields'].tolist(),'layout')
    t=a['t_ns']
    stop=start+300*MS
    require(t[0]==proof['proof']['init_ns'] and t[-1]==stop-1 and min(np.diff(t))>0 and
            max(np.diff(t))<=500000,'clock')
    tc=d['target_board_ns']
    clip=slice(tc.searchsorted(t[0]-12*MS,'right')-1,tc.searchsorted(stop))
    raw=d['target'][clip,:,:6]
    np.testing.assert_array_equal(a['command'],raw)
    np.testing.assert_array_equal(a['cmd_board_ns'],tc[clip])
    require(hashlib.sha256(tc[clip].tobytes()+raw.tobytes()).hexdigest()==proof['proof']['extended_sha256'],'history')
    lag=np.zeros(16,dtype=np.int64)
    lag[::4]=4*MS
    lag[FRONT]=ms*MS
    np.testing.assert_array_equal(a['lag_ns'],lag)
    np.testing.assert_array_equal(a['effective_command_index'],tc[clip].searchsorted(t[:,None]-lag,'right')-1)
    if ms==0:
        with np.load(root/'越阈复核'/(name+'_probe.npz')) as old:
            for key in ('q','dq','gyro','tau','quat_xyzw','t_ns'):np.testing.assert_array_equal(a[key],old[key])
    ix=(d['state_board_ns']>=t[0])&(d['state_board_ns']<stop)
    st=d['state_board_ns'][ix]
    measured=d['state'][ix,:,:2]
    sim=np.stack([sample(t,st,a[k]) for k in ('q','dq')],axis=-1)
    early=(st>=start)&(st<start+50*MS)
    mse=np.mean((sim[early][:,FRONT,1]-measured[early][:,FRONT,1])**2,axis=0)
    np.testing.assert_allclose(mse,proof['early_mse'],atol=1e-12,rtol=0)
    out=[]
    for x in proof['edges']['release']:
        joint=x['joint']
        idx=NAMES.index(joint)
        row=table.pop((name,proof['model'],joint))
        valid=idx in eligible
        require(row['command_ns']==(str(start) if valid else '') and x['command_ns']==(start if valid else None),'stamp')
        line=dict(segment=name,ms=ms,joint=joint,front=idx in FRONT,
                  rmse50=float(np.sqrt(mse[FRONT.index(idx)])) if idx in FRONT else None)
        events=[]
        for label,obs in [('real',measured),('sim',sim)]:
            hit=detect(st,obs[:,idx,:],start,cmd[:,idx]) if valid else dict(status='no_eligible_edge_at_boundary')
            events.append(hit)
            compare(hit,x[label])
            require(row[label+'_status']==hit['status'] and row[label+'_ms']==str(hit.get('delay_ms','')),'delay')
            for key in ('status','first_feedback_ns','confirmation_ns','delay_ms'):
                line[label+'_'+key]=hit.get(key)
        require(recorded.setdefault((name,joint),events[0])==events[0],'real sample changed')
        agreement=pair(*events)
        require(bool(x['pair'])==bool(agreement),'pairability')
        if agreement:compare(agreement,x['pair'])
        for key in ('real_minus_sim_ms','bracket_ms','sample_within_4ms','interval_within_4ms'):
            line[key]=(agreement or {}).get(key)
            if line[key] is None:require(not row[key],'false pair')
            elif type(line[key]) is bool:require(row[key]==str(line[key]),'gate')
            else:np.testing.assert_allclose(json.loads(row[key]),line[key],atol=1e-10,rtol=0)
        out.append(line)
    return out,dict(source=sha(f),metrics=sha(j),samples=len(t),early_samples=int(sum(early)))


def group(rows,names,ms,front=True):
    items=[r for r in rows if r['segment'] in names and r['ms']==ms and (r['front'] or not front)]
    use=[r for r in items if r['real_minus_sim_ms'] is not None]
    require(len(items)==len(names)*(2 if front else 16),'missing entries')
    return dict(pairs=len(use),point=sum(r['sample_within_4ms'] for r in use),
        full=sum(r['interval_within_4ms'] for r in use),
        mae_ms=float(np.mean([abs(r['real_minus_sim_ms']) for r in use])),
        rms50=float(np.sqrt(np.mean([r['rmse50']**2 for r in use]))) if front else None)


def run(root):
    folder=root/'等效滞后'
    plan=read(folder/'plan.json')
    frozen=read(folder/'frozen.json')
    require(plan['train']==TRAIN and plan['check']==TEST and frozen['best']==6 and
            {r['segment'] for r in frozen['train']}==set(TRAIN),'scope')
    require(min((v,i) for i,v in enumerate(frozen['ranking']) if v is not None)[1]==6,'frozen rank')
    raw=root/'跨场原片'
    manifest=read(raw/'sessions.json')
    csvpath=folder/'边沿时延.csv'
    with csvpath.open(encoding='utf-8-sig') as fp:
        rs=[r for r in csv.DictReader(fp) if r['phase']=='release']
    cells={(r['segment'],r['model'],r['joint']):r for r in rs}
    require(len(cells)==len(rs)==160,'coverage')
    rows=[]
    recorded={}
    evidence={}
    for name in TRAIN+TEST:
        f=raw/(name+'.npz')
        require(sha(f)==manifest['cases'][name]['sha256'],'source')
        d=load(f)
        for ms in [0,6]:
            data,quality=one(root,cells,name,ms,d,recorded)
            rows.extend(data)
            evidence[name+'_'+str(ms)]=quality
    require(not cells,'unverified rows')
    results={groupname:{str(ms):group(rows,items,ms,front) for ms in [0,6]}
             for groupname,items,front in [('train_front',TRAIN,True),('test_front',TEST,True),
                 ('C_front',TEST[:2],True),('D_front',TEST[2:],True),('test_all',TEST,False)]}
    for k,v in results.items():print(k,v)
    with (OUT/'release.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with (OUT/'results.json').open('w') as f:
        json.dump(dict(release=results,inputs=evidence,source_sha=sha(csvpath),code=sha(Path(__file__)),
            detector=sha(OUT.parent/'native_check/check.py')),f,indent=2)


if __name__=='__main__':run(Path(sys.argv[1]))

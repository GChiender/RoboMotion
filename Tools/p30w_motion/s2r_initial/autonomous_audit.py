"""Read back the fixed-grid evidence and check continuity and MIT timing without retuning."""
from pathlib import Path
import sys,csv,json
import numpy as np
from .autonomous import (WORK,MS,prior,TRAIN,TEST,W,ARMS,mj,require,
                         policy_clock,csv_out,sha,write)

ROOT=Path(__file__).resolve().parents[3]


def residues(t,origin):
    return ((t-origin+5*MS)%(10*MS)-5*MS)/MS


def prefix(first,last):
    for k,v in first.items():np.testing.assert_array_equal(v,last[k][:len(v)])


def verify(inputs,name,z):
    raw,y,lag,fp,truth,imu,_=prior.read(inputs,name)
    t=z['board']
    np.testing.assert_array_equal(t,y['board'])
    np.testing.assert_array_equal(imu,z['imu'])
    np.testing.assert_array_equal(truth,z['actual'])
    a=z['sim']
    xi=np.asarray([list(z['names']).index(k)+(26 if j in W else 10) for j,k in enumerate(ARMS)])
    np.testing.assert_array_equal(a[:,xi],z['predict'])
    np.testing.assert_allclose(np.linalg.norm(a[:,3:7],axis=1),1.,atol=1e-11,rtol=0.)
    tt=z['ticks']
    ticks=np.r_[tt[0]+np.arange(-300,0)*10*MS,tt]
    cmd=raw['cmd_board_ns']
    ids=np.searchsorted(cmd,ticks-lag*1000,'left')-1
    np.testing.assert_array_equal(ids,z['request_idx'])
    require(np.all(np.diff(tt)==10*MS) and np.all(ids[300:]>=0),'time')
    keep=raw['target_board_ns'][1:][np.any(np.diff(raw['target'][:,:,:6],axis=0)!=0,axis=(1,2))]
    row=dict(source=name,span_s=(t[-1]-t[0])/1e9,clock_ms=residues(tt[0],t[0]),
             steps=len(tt),pad=int(sum(ids<0)),elapsed_min_ms=min(tt-cmd[ids[300:]])/MS)
    for tag,lo,hi in [('pre',t[0]-2_000*MS,t[0]),('score',t[0],t[-1])]:
        r=residues(keep[(keep>=lo)&(keep<hi)],tt[0])
        row[tag+'_n']=len(r)
        row[tag+'_median_ms']=np.median(r)
        row[tag+'_p95abs_ms']=np.quantile(abs(r),.95)
        row[tag+'_within_0p5ms']=np.mean(abs(r)<=.5)
    return row


def run(inputs,root):
    train=root/'训练';study=root/'复验'
    source,raw,prev,auto,old,base=inputs
    fp=sha(train/'freeze.json')
    require(json.loads((study/'plan.json').read_text())['freeze']==fp,'freeze mismatch')
    with (study/'轨迹.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    paths={r['file']:r for r in rows}
    clocks=[]
    for name,meta in paths.items():
        p=study/name
        require(sha(p)==meta['sha256'],'trajectory')
        with np.load(p) as z:row=verify(inputs,meta['source'],z)
        clocks.append(dict(file=name,**row))
    keys=['clock','ticks','history','request_idx','shaped','walking','control','mit']
    first=np.load(study/'D1_all_0.npz')
    last=np.load(study/'D2_all_0.npz')
    prefix({k:first[k] for k in keys},last)
    for n in ('CL2','CR1','CL3','CR2'):
        a=np.load(study/(n+'_idle_0.npz'));b=np.load(study/(n+'_all_0.npz'))
        for k in a:np.testing.assert_array_equal(a[k],b[k])
    data=[raw,source/'inputs.json',base/'design.json',base/'policy.json']
    for label,info in json.loads((source/'inputs.json').read_text())['data'].items():
        if label in TRAIN+TEST and label.startswith('C'):
            p=prev/info['source']
            data.extend([p,p.with_suffix('.json'),auto/p.stem/'data/arbitrated_se2.jsonl.gz',old/(p.stem+'_v2.npz')])
    for n in TRAIN+TEST:data.append(base/(n+'_sr9_0.npz'))
    code=sorted(Path(__file__).parent.glob('autonomous*.py'))+sorted(WORK.glob('test*.py'))+[WORK/'plan.md',WORK/'reproduce.sh']
    for name in ('s2r_traction/steer','s2r_traction/grid','s2r_transfer/timed','s2r_cycle/reclock',
         's2r_cycle/policy_rebuild','s2r_contact/transfer','s2r_contact/policy_closed','s2r_contact/policy_clock',
         's2r_contact/policy_forecast','s2r/identify','s2r/native','s2r_rgb/contact','s2r_jointloop/phase','s2r_jointloop/phase_period'):
        code.append(Path(__file__).parents[1]/(name+'.py'))
    code.append(policy_clock.BRIDGE)
    proof=dict(freeze=fp,series=len(clocks),prefix_checked=keys,shared_steps=len(first['ticks']),
              total_steps=len(last['ticks']),training=TRAIN,regression=TEST,
              urdf=json.loads((source/'inputs.json').read_text())['urdf'],onnx=policy_clock.prior.HASHES,
              version=dict(python=sys.version.split()[0],mujoco=mj.__version__,numpy=np.__version__,ort=policy_clock.prior.ort.__version__),
              ruckig=sha(policy_clock.LIB),
              inputs={str(p.relative_to(raw.parents[3])):sha(p) for p in data},
              worktree={str(p.relative_to(ROOT)):sha(p) for p in code})
    csv_out(root/'发布时钟.csv',clocks)
    write(root/'复核.json',proof)
    print(fp,len(paths),proof['shared_steps'],proof['total_steps'])


if __name__=='__main__':
    *src,dest=map(Path,sys.argv[1:])
    run(tuple(src),dest)

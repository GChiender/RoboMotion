"""Readback, single-wheel sensitivity, alternate integration path and recovery hashes."""
from pathlib import Path
import csv,json,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from s2r.native import record
from s2r_contact import policy_clock
from .phase import (BASE,TRAIN,TEST,LEGS,WHEELS,MS,WORK,independent,contact,
                    csv_out,require,read,write,sha)
from .phase_predict import forecast
from .phase_seed import advance
from .phase_period import windows

ROOT=Path(__file__).resolve().parents[3]


def single(cfg,t,x,axis):
    a=np.asarray(cfg['coef'])
    u=2*np.pi*t*cfg['hz']
    h=np.stack([np.ones(len(u)),np.sin(u),np.cos(u)],axis=1)
    b=np.linalg.solve(h.T@h,h.T@x)
    z=(a[2,axis]+1j*a[1,axis])*(b[2]-1j*b[1])
    require(abs(z)>1.e-7,'low energy')
    return np.angle(z)


def orthogonal(a,b):
    x,y=np.fft.fft(a,axis=0)/len(a),np.fft.fft(b,axis=0)/len(b)
    dc=(b.mean(0)-a.mean(0))**2
    amp=((abs(x[1:])-abs(y[1:]))**2).sum(0)
    phase=np.sum(4*abs(x[1:])*abs(y[1:])*np.sin(.5*(np.angle(y[1:])-np.angle(x[1:])))**2,axis=0)
    return dc,amp,phase


def table(f):
    with f.open(encoding='utf-8-sig') as a:return list(csv.DictReader(a))


def rerun(job):
    sources,folder,n=job
    raw,y,lag,fp,actual,imu,_=read(sources,n)
    z=dict(np.load(folder/(n+'_sr9.npz')))
    with np.load(fp) as old:
        for k in old:np.testing.assert_array_equal(old[k],z[k])
    np.testing.assert_array_equal(z['actual'],actual)
    np.testing.assert_array_equal(z['imu'],imu)
    np.testing.assert_array_equal(z['real_angle'],y['angle'])
    for k in ('selected','sr9'):
        w=dict(np.load(folder/(n+'_'+k+'.npz')))
        cmd={field:raw[field].copy() for field in ['cmd_board_ns','cmd']}
        engine=independent(cmd,w['board'],lag,w['params'])
        states=[]
        for _ in range(len(w['board'])):
            states.append(record(engine))
            engine.step(None)
        np.testing.assert_array_equal(w['sim'],states)
        np.testing.assert_array_equal(w['sim_mit'],engine.targets)
        np.testing.assert_array_equal(w['actual'],actual)
        np.testing.assert_array_equal(w['imu'],imu)
        np.testing.assert_array_equal(w['real_angle'],y['angle'])
    y=dict(np.load(folder/(n+'_output.npz')))
    bank=json.loads((folder/'bank.json').read_text())['models']
    for stop in [100,len(z['board'])//2,len(z['board'])-50]:
        tx=z['board'][:stop]
        c=z['cmd_t']<=tx[-1]
        output=forecast(bank,tx,z['cmd_t'][c],z['se2'][c],z['predict'][:stop])
        for k in output:np.testing.assert_allclose(output[k],y[k][:stop],atol=1.e-12,rtol=0)
    return dict(name=n,frames=len(states),matched=['sr9','selected'],prefixes=3,reference=sha(fp))


def check_spectrum(folder,details):
    scores=table(details/'逐轴.csv')
    blocks={}
    for row in scores:blocks.setdefault((row['source'],row['model'],row['window']),[]).append(row)
    err=0.;counter=0
    for n in TRAIN+TEST:
        base=dict(np.load(folder/(n+'_sr9.npz')))
        pred=dict(np.load(folder/(n+'_output.npz')))
        active=windows(base['board'],base['edges'])
        for k in set(r[1] for r in blocks if r[0]==n):
            if k in pred:x=pred[k]
            else:x=np.load(folder/(n+'_'+k+'.npz'))['predict']
            for label,sel in active.items():
                key=label.replace('L_','R_') if n.startswith('CR') else label
                rows=blocks[n,k,key]
                assert [r['joint'] for r in rows]==list(contact.NAMES)
                truth=base['actual'][sel];trial=x[sel]
                direct=np.mean((trial-truth)**2,axis=0)
                for field,obs in zip(('mse','bias2','spectrum2','phase2'),(direct,*orthogonal(truth,trial))):
                    values=np.array([float(r[field]) for r in rows])
                    err=max(err,float(max(abs(obs-values))))
                counter+=len(rows)
    require(err<1.e-10 and counter==len(scores),'energy')
    return dict(max_abs=err,axis_count=counter)


def validate_seed(bank,folder):
    rows=[]
    for r in table(folder/'历史起点.csv'):
        n=r['segment']
        cfg=bank[r['model']]
        z=dict(np.load(folder/(n+'.npz')))
        t=(z['anchor_t']-z['start'])*1e-9
        require(t.min()>=.8 and t.max()<2. and min(z['t']-z['start'])>=2020*MS,'chronology')
        u=(z['t']-z['start'])*1.e-9
        base=np.array(cfg['coef'])
        init=[]
        for i,j in enumerate(WHEELS):
            delta=single(cfg,t,z['anchor_wheels'][:,i],j)
            pred=advance(cfg,u,delta)
            other=[w for w in WHEELS if w!=j]
            rms=lambda mode,d:float(np.mean((mode[:,d]-z['actual'][:,d])**2)**.5)
            rows.append(dict(source=n,wheel=contact.LEGS[i],phase_deg=np.degrees(delta),
                       leg=rms(pred,LEGS),other3=rms(pred,other),other3_unseeded=rms(z['wave'],other),
                       other3_full=rms(z['seed'],other)))
            # Recombine independent scalar fits with complex amplitudes.
            b=cfg['hz']*t*2*np.pi
            A=np.c_[np.cos(b),np.sin(b),b*0+1]
            fit=np.linalg.lstsq(A,z['anchor_wheels'][:,i],rcond=None)[0]
            init.append((fit[0]-1j*fit[1])*(base[2,j]+1j*base[1,j]))
        np.testing.assert_allclose(advance(cfg,u,np.angle(np.sum(init))),z['seed'],atol=1.e-11,rtol=0)
    return rows


def run(sources,out):
    search,folder,detail,idle,history=[out/k for k in ('辨识','闭环','分解','间歇','历史预测')]
    source,raw,prev,auto,old,base=sources
    check=json.loads((folder/'checks.json').read_text())
    require(check['frozen']==sha(folder/'bank.json'),'freeze')
    bank=json.loads((folder/'bank.json').read_text())['models']
    require({v['source'] for v in bank.values()}==set(TRAIN),'template contamination')
    for k in ('coarse','fine','slow'):
        rows=json.loads((search/(k+'.json')).read_text())
        require(all(r['source'] in TRAIN for r in rows),'training contamination')
    with ProcessPoolExecutor(max_workers=4) as pool:
        checks=list(pool.map(rerun,[(sources,folder,n) for n in TRAIN+TEST]))
    energy=check_spectrum(folder,detail)
    one=validate_seed(bank,history)
    csv_out(out/'单轮锁相.csv',one)
    for row in table(idle/'间歇.csv'):
        p=idle/row['file']
        require(sha(p)==row['sha256'],'synthetic trace')
        z=np.load(p);oldz=np.load(folder/('D1_'+row['model']+'.npz'))
        i=int(row['prefix'])
        np.testing.assert_array_equal(z['sim'][:i],oldz['sim'][:i])
    data=[raw,source/'inputs.json',base/'design.json',base/'policy.json']
    for label,info in json.loads((source/'inputs.json').read_text())['data'].items():
        data.append(source/info['file'])
        if label.startswith('C'):
            p=prev/info['source']
            data.extend([p,p.with_suffix('.json'),auto/p.stem/'data/arbitrated_se2.jsonl.gz',old/(p.stem+'_v2.npz')])
    for n in TRAIN+TEST:data.append(base/(n+'_sr9_0.npz'))
    code=sorted(Path(__file__).parent.glob('phase*.py'))+sorted(WORK.glob('test*.py'))+[WORK/'plan.md']
    for name in ('s2r_traction/steer','s2r_traction/grid','s2r_transfer/timed','s2r_cycle/reclock',
         's2r_cycle/policy_rebuild','s2r_contact/transfer','s2r_contact/policy_closed','s2r_contact/policy_clock',
         's2r_contact/policy_forecast','s2r/identify','s2r/native','s2r_rgb/contact'):
        code.append(Path(__file__).parents[1]/(name+'.py'))
    code.append(policy_clock.BRIDGE)
    proof=dict(sim=checks,energy=energy,training=TRAIN,regression=TEST,alias='same D session, development only',
              urdf=json.loads((source/'inputs.json').read_text())['urdf'],onnx=policy_clock.prior.HASHES,
              version=dict(python=sys.version.split()[0],mujoco=mj.__version__,numpy=np.__version__,ort=policy_clock.prior.ort.__version__),
              ruckig=sha(policy_clock.LIB),
              inputs={str(p.relative_to(raw.parents[3])):sha(p) for p in data},
              worktree={str(p.relative_to(ROOT)):sha(p) for p in code})
    print(energy,flush=True)
    write(out/'复核.json',proof)


if __name__=='__main__':
    *src,out=map(Path,sys.argv[1:])
    run(tuple(src),out)

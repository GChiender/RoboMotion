"""Independent short-horizon audit. No writes. Run in the project's p30-sim2sim environment."""
from pathlib import Path
from collections import defaultdict
from unittest.mock import patch
import csv, hashlib, json, sys
import numpy as np
from s2r_traction import steer
from s2r_initial import state,autonomous
from s2r_clock import engine, timing
from s2r_contact import policy_clock
from s2r_settle import short

MS=1_000_000
HERE=Path(__file__).resolve().parent
autonomous.WORK=engine.SCRATCH=policy_clock.WORK=HERE


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def rows(path,*fields):
    a=read(path)
    b={tuple(r[k] for k in fields):r for r in a}
    assert len(a)==len(b)
    return b


def table(path):
    with np.load(path,allow_pickle=False) as f:return dict(f)


def config(inputs,freeze,data):
    src=Path(short.__file__)
    meta=json.loads((data/'design.json').read_text())
    assert sha(src)==meta['code'] and sha(HERE.parent/'feedback/short.md')==meta['plan']
    assert meta['fit']==sha(freeze/'frozen.json')
    old=json.loads((freeze/'frozen.json').read_text())
    assert old['design']==sha(freeze/'design.json') and old['trace']==sha(freeze/'搜索.csv')
    assert meta['horizon_ms']==meta['stride_ms']==200
    scheme=json.loads((freeze/'design.json').read_text())
    assert scheme['code']==sha(src.parent.parent/'s2r_initial/asym.py')
    assert 'train on D1 only' in scheme['stage']
    assert scheme['source']['raw']==sha(inputs[1])
    fits=defaultdict(dict)
    for r in read(freeze/'搜索.csv'):
        v=tuple(float(r[k]) for k in ('loss','loss_diff','hip','hip_diff','drag','drag_diff'))
        anchors=[float(r[k])/k0 for k,k0 in [('leg',.04),('wheel',2.),('gyro',.2),('tilt',1.),('yaw',3.)]]
        value=sum(anchors)/5+.65*abs(float(r['hz'])-float(r['reference']))/.04+(1-int(r['stable']))*1000
        assert abs(value-float(r['cost']))<1e-10 and r['turn'] not in fits[v]
        fits[v][r['turn']]=value
    assert len(fits)==old['rows']==188 and all(set(d)=={'L','R'} for d in fits.values())
    value,v=min((.35*sum(s.values())+.30*max(s.values()),q) for q,s in fits.items())
    assert list(v)==old['best'] and abs(value-old['score'])<1e-10
    assert json.loads((inputs[-1]/'design.json').read_text())['lag']==1450
    return old['best']


def get(inputs,data):
    for rec in read(data/'轨迹.csv'):
        n,tag=rec['source'],rec['segment']
        raw,meta,_,_=steer.read(*inputs[:-1],n,False)
        path=data/rec['file']
        assert sha(path)==rec['sha256']
        z=table(path)
        t=meta['board']
        a,b=meta['edges'][int(n.startswith('D') and tag.endswith('R'))]
        starts=np.flatnonzero((t>=a+10**9)&(t+200*MS<=b-10**9))[::10]
        np.testing.assert_array_equal(z['start_ns'],t[starts])
        assert len(starts)==int(rec['n'])==int(rec['total'])
        assert len(np.unique(z['board']))==10*len(starts)
        assert np.all(np.diff(t)==20*MS)
        assert list(z['joint_names'])==list(raw['joint_names'])
        order=np.array([list(z['axis_names']).index(k) for k in raw['joint_names']])
        np.testing.assert_array_equal(order,z['order'])
        yield n,tag,raw,z,t,starts,order,int(meta['edges'][0,0])


def replay(inputs,data,fit):
    reused=fresh=0
    for n,tag,raw,z,t,starts,order,onset in get(inputs,data):
        saved={'sr9':short.Reset(),'asym':short.Reset()}
        # Reverse window order to challenge residual simulator or controller state.
        for j in reversed(range(len(starts))):
            i=starts[j]
            at=int(t[i])
            snap={}
            for key in ('imu','state','target','cmd'):
                tm=key+'_board_ns'
                mask=raw[tm]<at
                for field in (tm,key):snap[field]=raw[field][mask].copy()
            # Build synthetic constant future inputs directly from the strict prefix.
            c=snap.pop('cmd');u=snap.pop('cmd_board_ns')
            req=dict(cmd_board_ns=np.r_[u,at+np.arange(24)*10*MS],
                     cmd=np.r_[c,np.tile(c[-1],(24,1))])
            # Include an exact-cut sample and poison all later request values.
            fake=np.r_[c,np.zeros((2,3))+np.nan]
            adversary=short.hold(np.r_[u,at,at+1],fake,at,200*MS)
            for key in req:np.testing.assert_array_equal(req[key],adversary[key])
            board=np.arange(-i,11,dtype=np.int64)*20*MS+at
            assert onset<at and snap['target_board_ns'][-1]<at
            np.testing.assert_array_equal(board,t[:i+11])
            obs=state.estimate(snap,at,onset,np.argsort(order))
            clock=timing.anchor(obs['times'],at)
            for kind,params in [('sr9',None),('asym',fit)]:
                def check(actual):
                    for k in ('sim','mit','ticks','profile','target_index','fire'):
                        np.testing.assert_array_equal(actual[k],z[kind+'_'+k][j])
                if j==0:
                    check(engine.run(req,board,1450,i,clock,'both',obs,params))
                    fresh+=1
                factory=saved[kind]
                if factory.last is None:
                    factory.last,_=engine.create(req,board,1450,clock[0],params)
                with patch.object(engine,'create',factory.create):
                    check(engine.run(req,board,1450,i,clock,'both',obs))
                reused+=1
        print(tag,len(starts),'prefix-only, reversed',flush=True)
    assert reused==660 and fresh==16
    print('reset rollouts',reused,'fresh crosschecks',fresh)



def validate(inputs,data):
    accepted=rows(data/'支持.csv','segment','start_ns')
    per=rows(data/'逐窗.csv','segment','start_ns','mode','horizon_ms')
    group=rows(data/'分段.csv','source','mode','horizon_ms')
    axis=rows(data/'分轴.csv','source','mode','horizon_ms','axis')
    assert (len(accepted),len(per),len(group),len(axis))==(330,5280,240,4560)
    errors=defaultdict(list)
    counts=defaultdict(int)
    tol=defaultdict(float)
    changes=[]
    ages=[]
    close=np.testing.assert_array_equal
    def prior(clock,q):return np.searchsorted(clock,q,'right')-1
    def rms(x):return float(np.mean(x*x)**.5)
    def compare(rec,key,val):
        assert np.isfinite(val) and np.isfinite(float(rec[key]))
        tol[key]=max(tol[key],abs(float(rec[key])-val))
    for n,tag,raw,z,t,starts,order,onset in get(inputs,data):
        names=list(raw['joint_names'])
        wheel=np.array([x.endswith('foot_joint') for x in names])
        leg=~wheel
        assert sum(wheel)==4 and sum(leg)==12
        lim=np.where(wheel,.15,.02)
        local=defaultdict(list)
        for j,i in enumerate(starts):
            at=int(t[i]);future=at+np.arange(1,11)*20*MS
            close(z['board'][j],future)
            key=(tag,str(at))
            item=accepted.pop(key)
            assert int(item['i'])==i and item['reason']=='ok' and item['source']==n
            assert int(item['driver_crosscheck'])==(j==1)
            prior_value={}
            gap=[]
            for prefix,field,budget in [('state','state',4),('imu','imu',10),('target','mit',4),('cmd','cmd',100)]:
                stamp=raw[prefix+'_board_ns']
                ix=int(np.flatnonzero(stamp<at)[-1])
                assert int(item[field+'_ns'])==stamp[ix] and 0<at-stamp[ix]<=budget*MS
                gap.append(at-stamp[ix])
                prior_value[prefix]=raw[prefix][ix]
            ages.append(gap)
            close(z['command'][j],prior_value['cmd'])
            after=(stamp>=at)&(stamp<=future[-1])
            changed=np.any(raw['cmd'][after]!=prior_value['cmd'])
            if changed:
                changes.append((tag,at,prior_value['cmd'].tolist(),raw['cmd'][after].tolist()))
            assert int(item['command_changed'])==int(changed)
            st=raw['state'][prior(raw['state_board_ns'],future)]
            assert np.all(st[:,:,5]==4096) and not np.any(st[:,:,6])
            truth=st[:,:,0].copy()
            truth[:,wheel]=st[:,wheel,1]
            imu=raw['imu'][prior(raw['imu_board_ns'],future),3:6]
            close(z['actual'][j],truth)
            close(z['gyro'][j],imu)
            s0=prior_value['state'];g0=prior_value['imu'][3:6]
            close(z['gyro_initial'][j],g0)
            h0=np.where(wheel,s0[:,1],s0[:,0])
            for kind in ('sr9','asym','constant','linear'):
                if kind in ('constant','linear'):
                    predicted=np.tile(h0,(10,1))
                    if kind=='linear':
                        predicted[:,leg]+=(future-at)[:,None]*1e-9*s0[leg,1]
                    rate=np.tile(g0,(10,1))
                else:
                    sim=z[kind+'_sim'][j]
                    assert sim.shape==(11,42)
                    close(sim[0,10:26][order],s0[:,0])
                    close(sim[0,26:42][order],s0[:,1])
                    close(sim[0,7:10],g0)
                    predicted=sim[1:,10:26][:,order].copy()
                    predicted[:,wheel]=sim[1:,26:42][:,order[wheel]]
                    rate=sim[1:,7:10]
                np.testing.assert_allclose(predicted,z[kind][j],rtol=0,atol=1.e-13)
                err=predicted-truth
                local[kind].append(err[-1])
                gy=rate-imu
                errors[n,kind].append(np.c_[err,gy])
                counts[n,kind]+=1
                for h in (20,40,100,200):
                    k=h//20-1
                    r=per.pop((*key,kind,str(h)))
                    assert int(r['i'])==i and r['source']==n
                    for a,b in dict(leg=rms(err[k,leg]),wheel=rms(err[k,wheel]),gyro=rms(gy[k]),passed=np.sum(abs(err[k])<=lim)).items():
                        compare(r,a,b)
        print('segment',tag,'wheel RMSE at 200ms',*[k+':%.5f'%rms(np.asarray(v)[:,wheel]) for k,v in local.items()])
    for (n,kind),vals in errors.items():
        x=np.asarray(vals)
        assert len(vals)==counts[n,kind]
        for j in range(10):
            key=(n,kind,str(20*(j+1)))
            r=group.pop(key)
            assert int(r['windows'])==len(x)
            v=np.linalg.norm(x[:,j],axis=0)/np.sqrt(len(x))
            for label,e,limit in zip(names+['gx','gy','gz'],v,np.r_[lim,[.05]*3],strict=True):
                a=axis.pop((*key,label))
                compare(a,'rmse',e)
                assert int(a['windows'])==len(x) and float(a['limit'])==limit and int(a['ok'])==int(e<=limit)
            joint=v[:16]
            for k,y in dict(leg=rms(x[:,j,:16][:,leg]),wheel=rms(x[:,j,:16][:,wheel]),gmax=v[16:].max(),
                    passes=sum(joint<=lim),worst_leg=joint[leg].max(),worst_wheel=joint[wheel].max()).items():
                compare(r,k,y)
            if kind in ('sr9','asym') and j in (0,9):
                print(n,kind,key[-1],r['passes'],r['leg'],r['wheel'],r['gmax'])
    print('max errors',dict(tol))
    print('changes',changes)
    print('ages min/max ns: state imu mit cmd',np.min(ages,axis=0),np.max(ages,axis=0))
    print('same strict cut points',len(ages),'window edges',len(ages)*10)
    assert len(changes)==1 and max(tol.values())<1.e-12
    assert not (accepted or per or group or axis)

if __name__=='__main__':
    *files,freeze,data,mode=sys.argv[1:]
    args=tuple(map(Path,files))
    fit=config(args,Path(freeze),Path(data))
    if mode=='replay':replay(args,Path(data),fit)
    elif mode=='validate':validate(args,Path(data))
    else:raise ValueError(mode)

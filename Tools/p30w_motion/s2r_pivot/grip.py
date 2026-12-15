"""Post hoc constraints for fixed continuous runs. Measurements never drive simulated states."""
from pathlib import Path
import json,sys
from concurrent.futures import ProcessPoolExecutor
from itertools import chain as flatten
import numpy as np
from . import grip_stream as stream,grip_math as g
from .grip_stream import chain,require,MS,sha,base,inputs,HERE,SRC,LEGS
from s2r_sweep.clock_review import table

GROUPS={'four':[0,1,2,3],'front':[0,1],'rear':[2,3],'FL_RR':[0,3],'FR_RL':[1,2]}
WIN=[(-400,0),(0,400)]+[(a,a+100) for a in range(-400,400,100)]
KEYS=('窗口','接触','轮组','序列')

def inverse(x):
    J,t,q,vel,ids=[x[k] for k in ('edge','t','q','vel','axes')]
    weights=np.ones((len(t),4))
    cover={}
    for tag,index in GROUPS.items():
        w=weights*np.isin(np.arange(4),index)
        parts,_=g.decompose(J,vel,ids,q,w)
        cover[tag]=parts.sum(1)
    parts,mis=g.decompose(J,vel,ids,q,weights)
    c,s=g.heading(q)
    heading=c*vel[:,5]+s*vel[:,4]
    middle,_=g.decompose(x['mid'],vel,ids,q,weights)
    rates=dict(gyro=heading,ideal=parts.sum(1),leg=parts[:,0],spin=parts[:,1],tilt=parts[:,2],centre=middle.sum(1))
    v2=vel.copy()
    v2[:,ids[:12]]=np.gradient(x['legs'],(t-t[0])*1.e-9,axis=0)
    fd,_=g.decompose(J,v2,ids,q,weights)
    rates['leg_fd']=fd[:,0]
    for n,offset in zip(('hip','thigh','calf'),(0,4,8)):
        v=np.zeros_like(vel)
        k=ids[offset:offset+4]
        v[:,k]=vel[:,k]
        item,_=g.decompose(J,v,ids,q,weights)
        rates[n]=item[:,0]
    np.testing.assert_allclose(rates['hip']+rates['thigh']+rates['calf'],rates['leg'],atol=1.e-10)
    np.testing.assert_allclose(rates['ideal'],cover['four'],atol=1.e-12)
    require(all(np.isfinite(w).all() for w in (*cover.values(),*rates.values(),mis)),'inverse')
    return cover,rates,mis

def physical(x):
    contacts=x['weight']
    J=x['J']
    torque,err=g.decompose(J,x['vel'],x['axes'],x['q'],contacts)
    loaded=contacts.sum(1)
    n=(contacts>0).sum(1)
    rates=torque.sum(1)
    require(np.all(~np.isfinite(rates[n<2])),'support rank')
    return rates,n,loaded

def process(name,k,at,x):
    t=x['t']
    sim=name!='real'
    kin,rates,mis=inverse(x)
    effect=g.by_axis(x['edge'],x['vel'],x['axes'],x['q'])
    np.testing.assert_allclose(effect[:,:12].sum(1),rates['leg'],atol=1.e-10)
    np.testing.assert_allclose(effect[:,12:].sum(1),rates['spin'],atol=1.e-10)
    if sim:
        weighted,n,total=physical(x)
        with np.load(SRC/(name+'.npz')) as f:
            coarse,orientation=f['t'],f['x'][:,[4,5,6,3]]
    windows=[];loads=[];groups=[];detail=[]
    desc=dict(arm=name,event=k)
    for i,ns in enumerate(t):
        row=dict(**desc,board_ns=ns,ms=(ns-at)/MS)
        row.update({key:vec[i] for key,vec in rates.items()})
        row.update({key:vec[i] for key,vec in kin.items() if key!='four'})
        row.update(mismatch=mis[i],height_span_mm=1000*x['gap'][i])
        if sim:
            row.update(estimated=weighted[i] if np.isfinite(weighted[i]) else None,n=n[i],
                       load_sum=total[i],slip_sq_N=x['loss'][i].sum())
            row.update({prefix+'_N':v for prefix,v in zip(LEGS,x['weight'][i])})
        detail.append(row)
    for a,b in WIN:
        limits=at+np.array([a,b])*MS
        cut=(t>=limits[0])&(t<limits[1])
        def deg(r):
            z,covered=g.integrate(t,r,limits)
            require(covered==b-a and z is not None,'coverage')
            return z
        ref=stream.turns.angles(t,x['q'],limits)[0]
        identity=dict(**desc,begin_ms=a,end_ms=b,samples=sum(cut))
        row=dict(**identity,yaw=ref,**{field:deg(v) for field,v in rates.items()})
        for j,kind in enumerate(['hip','thigh','calf','spin']):
            for i,leg in enumerate(LEGS):row[leg+'_'+kind]=deg(effect[:,4*j+i])
        discrepancy=[]
        for key,val in kin.items():
            rot=deg(val)
            discrepancy.append(rot)
            groups.append(dict(**identity,wheels=key,kinematic=rot,yaw=ref,diff_deg=rot-ref,
                rmse_rad_s=np.sqrt(np.mean((val[cut]-rates['gyro'][cut])**2))))
        row.update(diff_deg=row['ideal']-ref,spread_deg=np.ptp(discrepancy),
                   mismatch_rms=np.sqrt(np.mean(mis[cut]**2)),
                   height_span_mm=1000*np.mean(x['gap'][cut]),
                   gyro_rmse=np.sqrt(np.mean((rates['ideal'][cut]-rates['gyro'][cut])**2)))
        require(abs(row['gyro']-ref)<.15,'gyro and orientation')
        if sim:
            row['coarse_deg']=stream.turns.angles(coarse,orientation,limits)[0]
            observed=np.where(np.isfinite(weighted),rates['gyro'],np.nan)
            pred,covered=g.integrate(t,weighted,limits)
            baseline,check=g.integrate(t,observed,limits)
            require(covered==check and pred is not None,'partial coverage')
            common=np.where(np.isfinite(weighted),rates['ideal'],np.nan)
            power=x['loss'][cut].sum()
            loads.append(dict(**identity,supported_ms=covered,force_deg=pred,gyro_deg=baseline,
                        error=pred-baseline,same_four_deg=g.integrate(t,common,limits)[0],
                        moving_slip_m_s=np.sqrt(power/total[cut].sum()),
                        force_mean_N=np.mean(total[cut]),rank_loss=sum(n[cut]<2),all_four=sum(n[cut]==4),
                        **{prefix+'_N':v for prefix,v in zip(LEGS,x['weight'][cut].mean(0))}))
        windows.append(row)
    return windows,loads,groups,detail

def collect(name):
    raw,args,_,_=chain.setup()
    events=dict(**base.labels(raw,'D1'),**base.labels(raw,'D2'))
    if name=='real':
        base.phase.WORK=base.policy_clock.WORK=HERE
        world=base.phase.independent(args['cmd'],args['t'],base.old.LAG,args['params']).world
        gen=stream.observed(raw,world,args['names'],events)
    else:
        gen=stream.rollout(args,inputs('D1',raw,args),events,name)
    rows=[process(name,k,events[k],x) for k,x in gen]
    return [list(flatten.from_iterable(values)) for values in zip(*rows)]

def fixed():
    files=[Path(__file__),Path(stream.__file__),Path(g.__file__),HERE/'plan.md']
    files+=[Path(p.__file__) for p in (base,chain,chain.sim,stream.turns)]
    return {p.name:sha(p) for p in files}

def run(out):
    out.mkdir()
    before=fixed()
    with ProcessPoolExecutor(3) as pool:
        data=list(pool.map(collect,['real','sr9','full']))
    for k,group,count in zip(KEYS,zip(*data),(120,80,600,14440),strict=True):
        rows=list(flatten.from_iterable(group))
        require(len(rows)==count,k)
        table(out,k,rows)
    require(fixed()==before,'source change')
    manifest=dict(source=before,urdf=stream.URDF_DIGEST,trajectory=stream.PIN,sim={k:sha(SRC/(k+'.npz')) for k in ('sr9','full')},
                  raw=base.PINS[base.D/'备份/全场母源.npz'],model=stream.mj.__version__,
                  sha={p.name:sha(p) for p in sorted(out.glob('*.csv'))})
    with (out/'核验.json').open('x') as f:print(json.dumps(manifest,ensure_ascii=False,indent=2),file=f)
    print('verified',manifest['sha'])
if __name__=='__main__':run(Path(sys.argv[1]))

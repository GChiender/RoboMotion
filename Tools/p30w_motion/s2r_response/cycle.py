"""No retiming or refitting. Recompute the frozen physical grid against real samples."""
import csv,sys,json
from pathlib import Path
import numpy as np
from .cycle_math import split,peak,drift,BANDS
from s2r_sweep.clock_review import table
from s2r_pivot import free,rate_roll,rate_fit,contact
from s2r_pivot.free import MS,sha,DEV,CHECK,require
from s2r_prefix import score
from s2r_pivot.context import load
from . import cycle_math

HOME=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_response/cycle'
REF=contact.HERE/'接触'
CONTROL=contact.HERE/'筛查/整段.csv'
PINS={REF/'复验.json':'4d570986b181dcd50449e6a51d62e739c2d0f45c41affecd7e128690c5c50dfb',
    REF/'冻结.json':'5e864a4a5d3b5f58e6a3d92dc470e175a6b78cdac898b16d73218b005c1bd011',
    REF/'设计.json':'091d70504ecc25f78b7b26599180cb822afeb6a80b5ea3e261a2ae72359727f4',
    CONTROL:'f9290c597428c76ece717903a3efea337545aecac65303ab7b78587b0a3e97f4'}
CHANNELS={'leg':slice(0,12),'wheel':slice(12,16),'gyro':slice(16,19)}
LABELS=['bias_sq','nyquist']+[f'{name}_{part}' for name in
    ('slow','low','stride','second','third','high') for part in ('amp','phase')]
TWEAKS={'narrow':(.4,1.75,2.5,5.5,8.25),'wide':(.2,1.25,3.,5.5,8.25)}
COUNTS={'分解':6669,'汇总':1053,'频率':648,'阶段':405,'敏感性':2106}

def checked(t):
    if t.ndim!=1 or len(t)<2 or not np.all(np.diff(t)==20*MS):raise ValueError('clock')
    return t>t[0]

def parts(energy):
    return dict(zip(LABELS,energy,strict=True))

def cadence(real,sim,band,angle):
    f=peak(real)
    g=peak(sim)
    details=drift(real,sim,f) if f is not None else None
    require(f is not None and g is not None, 'no spectral peak')
    freq=(.3,1.5) if band=='low' else (1.5,2.75)
    common=(freq[0]<=min(f,g) and max(f,g)<freq[1] and max(f,g)/min(f,g)<=1.5)
    terms=cycle_math.partition(real,sim,freq,g-f)
    np.testing.assert_allclose(sum(terms.values()),angle,atol=1.e-12,rtol=1.e-11)
    return dict(real_hz=f,sim_hz=g,delta_hz=g-f,band=band,phase=angle,**terms,
                identified=int(common and details is not None),**(details if common and details else {}))

def detail(store,meta,axes,t,real,sim,mask,core,control):
    real=real[mask]
    sim=sim[mask]
    tag=dict(**meta,frames=len(sim),start_ns=int(t[mask][0]),end_ns=int(t[mask][-1]))
    err=sim-real
    power=split(real,sim)
    tweaked={k:split(real,sim,v) for k,v in TWEAKS.items()}
    unit='rad'
    band='low' if meta['series'] in DEV else 'stride'
    for group,j in CHANNELS.items():
        unit='rad' if group=='leg' else 'rad/s'
        z=dict(**tag,kind=group,unit=unit)
        error=err[:,j]
        mse=(error**2).mean()
        row=dict(**z,rmse=np.sqrt(mse),mse=mse,**parts(power[:,j].mean(1)))
        store['汇总'].append(row)
        for i in range(j.start,j.stop):
            store['分解'].append(dict(**z,axis=axes[i],bias=err[:,i].mean(),
                rmse=np.sqrt((err[:,i]**2).mean()),**parts(power[:,i])))
        for name,values in tweaked.items():
            band_i=1 if band=='low' else 2
            store['敏感性'].append(dict(**z,label=name,low_hz=TWEAKS[name][band_i-1],
              high_hz=TWEAKS[name][band_i],amp=values[2+2*band_i,j].mean(),
              phase=values[3+2*band_i,j].mean(),mse=mse))
        if meta['event']!='all':
            store['频率'].append(dict(**z,**cadence(real[:,j],sim[:,j],band,row[band+"_phase"])))
        else:
            np.testing.assert_allclose(row['rmse'],float(control[group]),rtol=1e-12,atol=1e-13)
            use=core[mask]
            require(use.any() and (~use).any(),'core')
            core_part=np.sum(error[use]**2)/error.size
            rest_part=np.sum(error[~use]**2)/error.size
            np.testing.assert_allclose(core_part+rest_part,mse)
            store['阶段'].append(dict(**z,core=int(use.sum()),outside=int((~use).sum()),
                core_rmse=np.sqrt(np.mean(error[use]**2)),outside_rmse=np.sqrt(np.mean(error[~use]**2)),
                core_part=core_part,outside_part=rest_part,mse=mse,source=control['source'],digest=control['digest']))

def group(store,k,raw,args,rows,hashes):
    t=args['t']
    total=checked(t)
    events={}
    core=np.zeros_like(total)
    for event,on,off,hold in rate_roll.get_cuts('D' if k=='D12' else k,raw,t):
        _,a,b=next(m for m in rate_fit.windows(on,off,hold) if m[0]=='core')
        mask=(t>a)&(t<=b)
        require(not (core&mask).any() and mask.sum()>300 and not mask[0],'core coverage')
        events[event]=mask
        core|=mask
    jt=raw['send_ns']
    it=raw['raw_imu_send_ns']
    state=jt.searchsorted(t,'right')-1
    imu=it.searchsorted(t,'right')-1
    order=[list(raw['joint_names']).index(a) for a in args['names']]
    require(min(state[0],imu[0])>=0 and min(np.diff(imu))>0 and min(np.diff(state))>0,'coverage')
    real=np.c_[raw['pose'][state][:,order],raw['raw_imu'][imu,3:6]]
    axes=[*args['names'],'gyro_x','gyro_y','gyro_z']
    for i in range(27):
        f=REF/f'{k}_{i:02d}.npz'
        control=rows[k,i]
        require(sha(f)==hashes[f.name]==control['digest'] and
            str(f.relative_to(contact.HERE))==control['source'],'reference')
        with np.load(f,allow_pickle=False) as src:z=dict(src)
        np.testing.assert_array_equal(z['t'],t)
        np.testing.assert_array_equal(z['axes'],args['names'])
        aligned=score.aligned(raw,z)
        sim=np.c_[z['x'][:,10:22],z['x'][:,38:42],z['x'][:,7:10]]
        np.testing.assert_array_equal(real[:,:16],aligned['actual'])
        np.testing.assert_array_equal(sim[:,:16],aligned['sim'])
        np.testing.assert_array_equal(sim[:,16:]-real[:,16:],aligned['gyro'])
        for event,mask in [('all',total),*events.items()]:
            detail(store,dict(series=k,trial=i,event=event),axes,t,real,sim,mask,core,control)
    print(k,len(t)-1,int(core.sum()),len(events),'x 27',flush=True)

def main(out):
    require(all(sha(p)==v for p,v in PINS.items()),'archived inputs')
    c=load(REF/'冻结.json')
    d=load(REF/'复验.json')
    require(c['choice']==15 and c['plan']==sha(REF/'设计.json') and d['frozen']==sha(REF/'冻结.json')
            and load(REF/'设计.json')['pins']==contact.pins(),'protocol')
    with CONTROL.open(encoding='utf-8-sig') as f:
        rows={(r['series'],int(r['trial'])):r for r in csv.DictReader(f)}
    require(len(rows)==135,'reference count')
    results={k:[] for k in COUNTS}
    for keys,hashes in [(DEV,c['training']),(CHECK,d['check'])]:
        for k,raw,args,_ in free.source(keys):
            group(results,k,raw,args,rows,hashes)
    counts={name:len(rows) for name,rows in results.items()}
    require(counts==COUNTS,'output rows')
    out.mkdir()
    for name,rows in results.items():table(out,name,rows)
    pins=[*PINS,Path(__file__),Path(cycle_math.__file__),Path(rate_roll.__file__),
          Path(rate_fit.__file__),HOME/'plan.md']
    proof=dict(model='P30W-C0-HW0D3',source={p.name:sha(p) for p in pins},historical=True,
         board_step_ms=20,realigned=False,shifts_ms=0,bands_hz=BANDS,sensitivity=TWEAKS,
         samples=counts,curves=len(c['training'])+len(d['check']),independent_holdout=False,device=False)
    with (out/'回执.json').open('x') as f:json.dump(proof,f,ensure_ascii=False,indent=2)
    print(counts)

if __name__=='__main__':main(Path(sys.argv[1]))

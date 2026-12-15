"""Attribute signed turn residuals to the intervals that incurred them, without segment resets."""
from pathlib import Path
import sys,json,csv
import numpy as np
from .switch import sides,phases,steps,yaw_rate,settled
from .switch_tape import PLANE,PIN,MODES,real,sha,validate,require,MS

def save(dest,name,rows):
    with (dest/(name+'.csv')).open('x',encoding='utf-8-sig') as fp:
        out=csv.DictWriter(fp,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def compute(mode,d):
    t=d['it'];jt=d['jt'];mt=d['mt'];ct=d['ct']
    origin,end=int(d['start']),int(d['end'])
    parts=d['parts']
    require(len(parts)==4 and end-origin==52_220*MS and len(jt)==len(mt)==26110 and len(t)==10444,'length')
    require((np.diff(ct)>0).all() and np.max(abs(d['cmd'][:,:2]))==0,'nonzero fore/side')
    for key in ('ct','mt','it','jt'):
        require((np.diff(d[key])>0).all(),'clock')
    ref=[r for r in real.load_rows(PLANE/'正式/连续.csv') if r['change']==mode]
    yaw=d['model']-d['obs']
    dy=np.diff(yaw,prepend=yaw[0])
    sim=d['sg'];obs=d['g']
    wr=yaw_rate(d['q'],obs);ws=yaw_rate(d['sq'],sim)
    iobs=np.degrees(steps(t,wr));isim=np.degrees(steps(t,ws))
    offset=np.degrees(steps(t,sim[:,2]-obs[:,2]))
    raw=d['raw'];mit=d['mit'];u=d['desired'];su=d['sdesired']
    err=d['sv']-d['v'];cmd=su-u
    diff=(d['sv']-su)-(d['v']-u)
    np.testing.assert_allclose(err,cmd+diff,atol=1.e-12,rtol=0.)
    validate_segments=phases(origin,end,parts)
    rms=real.rms
    rows=[];wheels=[];tails=[];new=[]
    def evaluate(idx,phase,lo,hi,suffix=''):
        clip='opening' if idx<0 else 'D'+str(idx+7)
        tag=dict(change=mode,clip=clip,stage=phase)
        sign=0 if idx<0 else [1,-1,1,-1][idx]
        a,b=t.searchsorted([lo,hi])
        i=slice(a,b)
        j=slice(*jt.searchsorted([lo,hi]))
        m=slice(*mt.searchsorted([lo,hi]))
        require(b>a and jt[j].size>0 and mt[m].size>0,'empty')
        k=slice(*ct.searchsorted([lo,hi]))
        high=d['cmd'][k,2]
        if phase in ('first','sustain'):
            require(len(high)>0 and (np.sign(high)==sign).all(),'direction')
        else:require((high==0).all(),'command not at zero')
        delta=mit[m]-raw[m]
        r=dict(**tag,sign=sign,start_ns=lo,stop_ns=hi,begin_ms=(lo-origin)/MS,
               duration_ms=(hi-lo)/MS,commands=len(high),n_imu=b-a,n_joint=jt[j].size,n_mit=mt[m].size,
               real_deg=d['obs'][b-1]-d['obs'][max(a-1,0)],sim_deg=d['model'][b-1]-d['model'][max(a-1,0)],
               add_deg=dy[i].sum(),local_deg=yaw[b-1]-yaw[a],bridge_deg=dy[a],
               global_deg=yaw[b-1],yaw_gyro_deg=isim[i].sum()-iobs[i].sum(),
               raw_gyro_deg=offset[i].sum(),observed_rate=obs[i,2].mean(),sim_rate=sim[i,2].mean(),
               gyro_bias=(sim[i,2]-obs[i,2]).mean(),gyro_rmse=rms(sim[i,2]-obs[i,2]),
               tilt_deg=rms(d['tilt'][i]),wheel_rmse=rms(err[j]),mit_wheel_rmse=rms(delta[:,12:,1]),
               mit_leg_rmse=rms(delta[:,:12,0]),mit_kd_rmse=rms(delta[:,12:,4]),
               mit_ff_rmse=rms(delta[:,12:,2]),hold_fraction=np.mean((raw[m,12:,4]==5).all(axis=1)))
        r.update(closure_deg=r['add_deg']-r['yaw_gyro_deg'])
        for key,group in zip(['wheel','target','follow'],[err,cmd,diff]):
            dv=sides(group[j])
            for n,name in enumerate(('L','R','RminusL')):
                r[f'{key}_{name}']=dv[:,n].mean()
        np.testing.assert_allclose(r['wheel_RminusL'],r['target_RminusL']+r['follow_RminusL'],atol=1e-12)
        if suffix:return r
        for n,name in enumerate(('FL','FR','RL','RR','L','R','RminusL')):
            def choose(values):
                return values[:,n] if n<4 else sides(values)[:,n-4]
            real_speed=choose(d['v'][j])
            sim_speed=choose(d['sv'][j])
            measured=choose(raw[m,12:,1])
            predicted=choose(mit[m,12:,1])
            wheels.append(dict(**tag,axis=name,measured=real_speed.mean(),sim=sim_speed.mean(),
                bias=choose(err[j]).mean(),rmse=rms(choose(err[j])),
                mit_measured=measured.mean(),mit_sim=predicted.mean(),mit_bias=(predicted-measured).mean(),
                mit_rmse=rms(predicted-measured),target_at_joint=choose(cmd[j]).mean(),follow=choose(diff[j]).mean()))
        return r
    for n,k,l,h in validate_segments:
        rows.append(evaluate(n,k,l,h))
    for n,(left,off) in enumerate(parts):
        stop=parts[n+1,0] if n<3 else end
        m=slice(*mt.searchsorted([off,stop]))
        timing={}
        for name,all_mit in [('board',raw),('policy',mit)]:
            v=all_mit[m,12:]
            where=settled(v)
            mask=((v[:,:,1]==0)&(v[:,:,4]==5)).all(axis=1)
            require(where>0 and not mask[:where].any(),'interrupted hold')
            timing[name]=mt[m][where]
        common=max(timing.values())
        y=evaluate(n,'common',common,stop,'hold')
        ii,jj=t.searchsorted([common,stop])
        prev=mt[mt.searchsorted(timing['board'])-1]
        tim=dict(change=mode,clip='D'+str(7+n),off=off,until=stop,common=common,
                 board_ms=(timing['board']-off)/MS,board_lower_ms=(prev-off)/MS,
                 policy_sample_ms=(timing['policy']-off)/MS,
                 policy_tick_ms=(timing['policy']-d['mt_age'][mt.searchsorted(timing['policy'])]-off)/MS,
                 common_imu_ns=t[ii],left_ms=(stop-t[ii])/MS)
        qr=d['obs'][jj-1]-d['obs'][ii];qs=d['model'][jj-1]-d['model'][ii]
        tags={'truth':qr,'prediction':qs,'bias':qs-qr,'gyro_bias':y['gyro_bias'],
              'wheel_rmse':y['wheel_rmse'],'mit_ff_rmse':y['mit_ff_rmse'],
              'mit_leg_rmse':y['mit_leg_rmse'],'mit_wheel_rmse':y['mit_wheel_rmse']}
        require(not tags['mit_wheel_rmse'] and not y['mit_kd_rmse'],'common hold')
        a,b=t.searchsorted([left,off])
        old=next(x for x in ref if x['clip']==tim['clip'])
        require(abs(float(old['end_deg'])-(yaw[b-1]-yaw[a]))<1e-9,'pulse')
        whole=yaw[jj-1]-yaw[b-1]
        tails.append(dict(**tim,**tags,total_reset=whole,until_common=whole-tags['bias']))
        for l in range(int(left),int(stop),100*MS):
            h=min(l+100*MS,stop)
            # Merge a possible trailing microsecond remainder into the preceding bin.
            if h-l<20*MS:continue
            if 0<stop-h<20*MS:h=stop
            a,b=t.searchsorted([l,h])
            j=slice(*jt.searchsorted([l,h]))
            new.append(dict(change=mode,clip=tim['clip'],from_off_ms=(l-off)/MS,
                t0=l,t1=h,imu=b-a,global_deg=yaw[b-1],add_deg=dy[a:b].sum(),
                wz_error=(sim[a:b,2]-obs[a:b,2]).mean(),speed_diff=sides(err[j])[:,2].mean(),
                target_diff=sides(cmd[j])[:,2].mean(),follow_diff=sides(diff[j])[:,2].mean()))
    require(sum(r['n_imu'] for r in rows)==len(t) and sum(r['n_joint'] for r in rows)==len(jt)
        and sum(r['n_mit'] for r in rows)==len(mt),'partition')
    grouped={}
    for n in ('before','first','sustain','brake','idle'):
        grouped[n]=sum(r['add_deg'] for r in rows if r['stage']==n)
    require(abs(sum(grouped.values())-float(ref[0]['end_deg']))<1e-9,'full D12')
    pooled=dict(change=mode,**grouped,reset=grouped['brake']+grouped['idle'],total_deg=sum(grouped.values()),
        common_deg=sum(v['bias'] for v in tails),observed_closure=d['obs'][-1]-iobs.sum(),
        model_closure=d['model'][-1]-isim.sum(),gyro_deg=isim.sum()-iobs.sum(),
        z_only_deg=offset.sum(),positive=sum(r['add_deg'] for r in rows if r['stage']=='sustain' and r['sign']==1),
        negative=sum(r['add_deg'] for r in rows if r['stage']=='sustain' and r['sign']==-1))
    return rows,wheels,tails,new,pooled


def run(folder,dest):
    validate()
    results=[];locks={}
    for key in MODES:
        with np.load(folder/(key+'.npz'),allow_pickle=False) as fp:
            data=dict(fp)
        results.append(compute(key,data))
        locks[key]={k:real.fingerprint(x) for k,x in data.items()}
    cols=list(zip(*results))
    groups=list(cols[4])
    for k in groups:
        for field in ('sustain','reset','total_deg'):
            k[field+'_delta']=k[field]-groups[0][field]
    dest.mkdir()
    series=[]
    for name,batches in zip(('分段','四轮','回零','百毫秒'),cols[:4],strict=True):
        rows=[r for batch in batches for r in batch]
        series.append(rows)
        save(dest,name,rows)
    save(dest,'合计',groups)
    meta=dict(source=locks,pin=PIN,implementation={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('switch*.py'))})
    with (dest/'来源.json').open('x') as f:json.dump(meta,f,indent=2)
    from .switch_report import report
    report(dest,groups,*series[:3])
    print('matched',len(groups),[len(v) for v in series])

if __name__=='__main__':run(*map(Path,sys.argv[1:]))

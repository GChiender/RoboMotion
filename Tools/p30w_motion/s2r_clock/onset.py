"""Same MIT event, same measurement grid and threshold estimator across four simulation hypotheses."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import joint_response as jr
from s2r_contact import full,body as b,tune
from s2r_contact.catalog import require,load,sha,read,write,csv_out
from .edge import AXES,STATE,TARGET,MS


def difference(real,sim):
    if not all(k.get('status')=='estimated' and k['channel']=='dq' for k in (real,sim)):
        return dict(delta=None,lo=None,hi=None,inside=None)
    a,z=real['interval_ms']
    c,d=sim['interval_ms']
    return dict(delta=d-z,lo=c-z,hi=d-a,inside=int(c-z>=-4 and d-a<=4))


def integrate(x,mit,age,bot,par):
    st,tt=x['t'],x['tc']
    i=st.searchsorted(mit-age*MS,'right')-1
    j=st.searchsorted(mit+75*MS)
    require(i>=0 and j<len(st),'edge outside')
    a,end=int(st[i]),int(st[j])
    imu=b.imu_index(x,i)
    init=b.gravity.initial(dict(imu=x['imu'][imu],q=x['state'][i,:,0],dq=x['state'][i,:,1]),x['R'])
    u=tt.searchsorted(a-12*MS,'right')-1
    v=tt.searchsorted(end,'right')
    require(u>=0 and x['tu'][imu]<=a and x['hu'][imu]<=x['hs'][i],'initialization')
    out=b.D.simulate(bot,a,end,init,tt[u:v],x['u'][u:v],par)
    require(np.diff(out['t_ns']).max()<=500000 and out['t_ns'][0]==a and out['t_ns'][-1]==end,'support')
    np.testing.assert_array_equal(out['effective_command_index'],b.st.effective(out['t_ns'],tt[u:v],b.D.parameter_arrays(par)[0]))
    return dict(joint_names=AXES,t_ns=out['t_ns'],q=out['q'],dq=out['dq'],mit_ns=tt[u:v],mit=x['u'][u:v],
        first_state_ns=st[i],first_imu_ns=x['tu'][imu],release=mit)


def trial(job):
    src,path,old,inputs,name,truth,grid,folder=job
    _,x=full.data(inputs,name,path,old,b.load(src,'D1L')['R'])
    require(list(b.D.JOINTS)==AXES,'axis order')
    mit=int(truth[0]['mit_ns'])
    w=dict(joint_names=AXES,state_fields=STATE,target_fields=TARGET[:6],state=x['state'],target=x['u'],
           state_send_ns=x['t'],state_mono_ns=x['hs'],target_send_ns=x['tc'],target_mono_ns=x['hc'])
    i=x['tc'].searchsorted(mit)
    require(x['tc'][i]==mit,'timestamp')
    changes=[]
    for j,n in enumerate(AXES):
        altered=np.flatnonzero(x['u'][i,j]!=x['u'][i-1,j])
        changes.append(dict(joint=n,field=TARGET[altered[0]],send_ns=mit,mono_ns=int(x['hc'][i])))
    rows=[]
    traces=[]
    for model,params in grid.items():
        bot,par=tune.make(params,tune.BASE)
        for age in (50,100,200):
            sim=integrate(x,mit,age,bot,par)
            v=jr.estimate_response(w,dict(changes=changes),sim)['joints']
            f=folder/f'{name}_{model}_{age}.npz'
            with f.open('xb') as stream:np.savez_compressed(stream,**sim)
            head=dict(turn=name,model=model,age=age,mit_ns=mit)
            traces.append(dict(**head,file=f.name,sha256=sha(f)))
            for z,record in zip(v,truth,strict=True):
                actual,fit=z['real'],z['sim']
                require(z['joint']==record['joint'] and actual['status']==record['onset_status'],'response')
                if record['observable']=='1':
                    require(float(record['upper_ms'])==actual['delay_ms'] and
                            float(record['lower_ms'])==actual['interval_ms'][0],'real departure')
                rows.append(dict(**head,joint=z['joint'],observable=record['observable'],real=actual['status'],
                    simulated=fit['status'],actual_ms=actual['delay_ms'],sim_ms=fit['delay_ms'],
                    real_channel=actual['channel'],sim_channel=fit['channel'],real_threshold=actual.get('dq_threshold_rad_s'),
                    sim_threshold=fit.get('dq_threshold_rad_s'),**difference(actual,fit)))
    return traces,rows


def run(src,raw,previous,prior,edge,folder):
    dest=folder/'响应'
    dest.mkdir()
    old=load(src/'inputs.json')['data']
    specs=load(prior)['models']
    stock=specs['stock']
    fit=specs['fit1']
    grid=dict(sr9=stock,fit1=fit,delay=stock[:-1]+fit[-1:],physical=fit[:-1]+stock[-1:])
    truth=read(edge/'起转128.csv')
    cases=list(dict.fromkeys(r['turn'] for r in truth))
    require(len(truth)==128 and len(cases)==8 and sum(int(r['observable']) for r in truth)==21,'support')
    write(dest/'design.json',dict(grid=grid,source=sha(edge/'起转128.csv'),fit=sha(prior),code=sha(Path(__file__)),
         estimator=sha(Path(jr.__file__)),primary_age=100))
    with ProcessPoolExecutor(max_workers=4) as pool:
        res=list(pool.map(trial,[(src,raw,previous,old,n,[v for v in truth if v['turn']==n],grid,dest)for n in cases]))
    rows=[r for _,group in res for r in group]
    csv_out(dest/'索引.csv',[r for files,_ in res for r in files])
    csv_out(dest/'逐轴.csv',rows)
    table=[]
    for model in grid:
        for age in (50,100,200):
            for group in ('C','D','both'):
                candidates=[r for r in rows if r['model']==model and r['age']==age and r['observable']=='1'
                    and (group=='both' or r['turn'][0]==group)]
                matched=[r for r in candidates if r['delta'] is not None]
                vals=np.array([r['delta'] for r in matched])
                table.append(dict(model=model,age=age,cohort=group,n=len(candidates),paired=len(vals),
                    feasible=sum(r['inside'] for r in matched),point_ok=int(sum(abs(vals)<=4)),
                    mean_abs=float(np.mean(abs(vals))) if len(vals) else None,
                    worst=float(max(abs(vals))) if len(vals) else None))
                if group=='both':print(*table[-1].values())
    csv_out(dest/'汇总.csv',table)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))

"""Recreate the history-only forecast after removing the complete future, audit timing and motion."""
from pathlib import Path
import csv,sys
import numpy as np
from . import time_predict as p,time_history as h
from .time_replay import events,e,need,TRAIN,REVIEW,MS,ids,match

def read(f):
    with f.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))

def run(main,old,out):
    folder=out/'预测'
    eng=p.s.world();eng.delay[:,0]=p.y.delays('full')
    summary=[];matches=[];episodes=[];direct=[]
    data=read(folder/'误差.csv')
    source=read(out/'原包.csv')
    need(len(data)==60 and len(source)==38,'raw paths')
    need([sum(int(q[k])for q in source)for k in ('imu','state','target')]==[28425,71064,71059],'raw count')
    for k,r,j,order,path in events(main,old):
        at=r['target_board_ns'][j]
        c=h.cut(r,at)
        # Only the external trigger time is known. There is no MIT value at or after it.
        c['target_board_ns']=np.r_[c['target_board_ns'],at]
        pre,start,speed,*_=p.source(c,j)
        c['target_board_ns']=c['target_board_ns'][:-1]
        history=h.select(c,at,order)
        pair=history['imu_skip'],history['state_skip']
        with np.load(folder/(k+'.npz'))as z:
            need(start==at==z['at'] and len(pre['target'])==20,'prefix')
            np.testing.assert_array_equal(speed,z['profile'])
            f,meta,clip=p.forecast(eng,pre,start,order,list(z['axes']),z['par'],speed,pair)
            for name,entry in f.items():np.testing.assert_array_equal(entry,z['history_'+name])
            command_error=abs(f['commands']-z['reference'])
            ticks=(command_error<=np.array([1e-6,1e-5,1e-8,1e-8,1e-8,1e-8])).all((1,2))
            ti=z['truth1']
            # Compare on the actual trigger and trigger+20/60ms, interpolating the bracketing H values.
            for window in (20,60):
                t=np.array([0,window*MS],np.int64)
                H=p.g.sample(ti,z['truth0'],t)
                ref=(H[1]-H[0]).sum()
                line=dict(case=k,window=window,observed=ref)
                for label in ['prior','history']:
                    val=(z[label+'_H'][2*window]-z[label+'_H'][0]).sum()
                    line[label]=val
                    line[label+'_error']=abs(val-ref)
                direct.append(line)
        cases,taps=match(k,r,j,order,speed)
        rows=[row for row in taps if pair==(row['imu_skip'],row['state_skip'])]
        need(len(rows)==10 and int(ticks[0])==rows[0]['packet_hits'],'first')
        matches.extend(rows)
        consumed=np.array([v['packet_hits'] for v in rows])
        episodes.append(dict(case=k,**history,first_u=rows[0]['imu_age_ns'],first_j=rows[0]['state_age_ns'],
          host_i=rows[0]['imu_host_age_ns'],host_j=rows[0]['state_host_age_ns'],conditional=consumed.sum(),
          autonomous=ticks.sum(),first_full=int(ticks[0]),cut_exact=1,prefix_inputs=20))
    e.table(out/'核验.csv',episodes)
    e.table(out/'已选包.csv',matches)
    e.table(out/'触发对齐.csv',direct)
    axes=read(folder/'逐轴.csv')
    for name,keys in [('develop',TRAIN),('review',REVIEW),('D2',REVIEW[:2]),('C2',REVIEW[2:]),('all',TRAIN+REVIEW),('extra',('small','pre'))]:
        sel=[u for u in episodes if u['case']in keys]
        metric=['gap20','gap60','leg','wheel','wx','wy','wz','gyro','leg_target_rms','max_leg','max_wheel']
        for method in ('prior','release','guard800','middle','latest','history'):
            rows=[r for r in data if r['case']in keys and r['mode']==method]
            n=len(rows)
            need(n==len(keys)==len(sel),'denominator')
            cell=dict(group=name,method=method,n=n,first_hits=sum(int(r['first_full'])for r in rows))
            for field in metric:cell[field]=np.mean([float(r[field])for r in rows])
            cell['all_gyro_pass']=sum(max(float(r[w])for w in ['wx','wy','wz'])<=.05 for r in rows)
            cell['all_leg_pass']=sum(float(r['max_leg'])<=.02 for r in rows)
            cell['all_wheel_pass']=sum(float(r['max_wheel'])<=.15 for r in rows)
            selected=[r for r in axes if r['case']in keys and r['mode']==method]
            need(len(selected)==19*n,'axes')
            for category,matcher,limit in [('leg',lambda x:'foot' not in x and x.endswith('joint'),.02),
                        ('wheel',lambda x:'foot' in x,.15),('gyro',lambda x:x.startswith('w'),.05)]:
                cell[category+'_pass']=sum(matcher(row['axis']) and float(row['rmse'])<=limit for row in selected)
            for w in (20,60):
                if method in ('prior','history'):
                    cell['exact'+str(w)]=np.mean([r[method+'_error']for r in direct if r['case']in keys and r['window']==w])
            summary.append(cell)
    e.table(out/'汇总.csv',summary)
    need(len(matches)==100,'updates')
    print('verified',len(episodes),'complete cut prefixes',sum(v['conditional']for v in episodes),'conditional',sum(v['autonomous']for v in episodes),'autonomous')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))

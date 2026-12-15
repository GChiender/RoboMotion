"""Audit the unchanged controller response and the separate measured MIT intervention."""
from collections import Counter
import csv,json,sys
from pathlib import Path
import numpy as np
from .axle_roll import NEED,q,e,s,p,evaluate,OLDER,versions
from .axle_rank import verify
from .axle_edge import classify
from s2r_reserve.rr_report import probe

def window(z,mode,k,r):
    time=r['state_ns']/q.MS
    v=p.g.sample(p.td,z[mode+'_dense'][:,38:42],r['state_ns'])
    for i,name in enumerate(z['axes'][-4:]):
        for left,right in [(20,40),(50,80)]:
            take=(time>left)&(time<=right)
            true=r['state'][take,12+i,1]
            pred=v[take,i]
            peak=np.argmax(abs(pred-true))
            force=z[mode+'_loads'][left*2:right*2,i,0]
            yield dict(case=k,mode=mode,axis=name,from_ms=left,to_ms=right,
              min_real=true.min(),min_sim=pred.min(),max_real=true.max(),max_sim=pred.max(),
              mean_force_N=force.mean(),rmse=s.RMS(pred-true),peak_error_ms=time[take][peak],
              sim_at_peak=pred[peak],real_at_peak=true[peak])

def totals(rows,axes,modes):
    for category,cases in [('dev',q.TRAIN),('review',q.REVIEW)]:
        for given in ('','_given'):
            for m in modes:
                mode=m+given
                sub=[a for a in rows if a['case'] in cases and a['mode']==mode]
                ax=[a for a in axes if a['case'] in cases and a['mode']==mode and a['band']=='all']
                NEED(len(sub)==4 and len(ax)==76,'count')
                r=dict(group=category,mode=mode)
                for f in sub[0]:
                    if f in ('case','mode'):continue
                    reduce=sum if f in ('first','later','clipped')else np.max if f in ('closure','peak_deg')else np.mean
                    r[f]=reduce([a[f]for a in sub])
                for key,suffix in [('wheel','foot_joint'),('RL','RL_foot_joint'),('RR','RR_foot_joint'),
                                   ('leg',('hip_joint','thigh_joint','calf_joint')),('gyro',('wx','wy','wz'))]:
                    r[key+'_ok']=sum(a['passed']for a in ax if a['axis'].endswith(suffix))
                print(category,mode,*[round(r[key],6)for key in ('RL','RR','wheel','leg','gyro','mit','tilt_deg')],
                      *[r[f+'_ok']for f in ('RL','RR','wheel','leg','gyro')])
                yield r

def report(main,cc,out):
    modes=verify(out)
    axes=[];rows=[];bands=[];ticks=[];contacts=[];edges=[];pulses=[];quality=[]
    with (out/'开发误差.csv').open(encoding='utf-8-sig')as f:
        dev={(a['case'],a['mode']):a for a in csv.DictReader(f)}
    for k,r,j,order,path in q.events(main,cc):
        if k not in q.TRAIN+q.REVIEW:continue
        u=r['target'][:,:,:6];t=r['target_board_ns']
        NEED(not np.ptp(u[j-5:j],axis=0).any(),'prior MIT')
        diff=np.ptp(u[j:j+10],axis=0)
        NEED(not diff[:,[0,1,3,4,5]].any() and diff.max()<.01,'new MIT stability')
        quality.append(dict(case=k,old_ns=t[j]-t[j-5],new_ns=t[j+10]-t[j],max_ff_Nm=diff.max(),input_sha256=e.sha(path)))
    for group,cases in [('dev',q.TRAIN),('review',q.REVIEW)]:
        for a,ax,bn,tk,z,r in evaluate(main,cc,out/group,cases,True):
            k,m=a['case'],a['mode']
            if group=='dev'and not m.endswith('_given'):
                ref=dev[k,m]
                NEED(all(float(v)==float(ref[key])for key,v in a.items() if key not in ('case','mode')),'repeat')
            if m=='m57':
                edges.extend(classify(k,r,z))
                with np.load(OLDER/group/(k+'_real.npz'))as real:
                    for key in ('ref','imu','imu_ns','state','state_ns','at','axes'):
                        np.testing.assert_array_equal(r[key],real[key])
                with (out/group/(k+'_measured.npz')).open('xb')as f:np.savez_compressed(f,**r)
            contacts.extend(probe(z,m,dict(case=k,mode=m),r))
            pulses.extend(window(z,m,k,r))
            axes.extend(ax);bands.extend(bn);ticks.extend(tk);rows.append(a)
    NEED(len(edges)==384 and len(rows)==8*len(modes)*2,'pair count')
    summary=list(totals(rows,axes,modes))
    for group,cases in [('dev',q.TRAIN),('review',q.REVIEW)]:
        print(group,Counter(r['status'] for r in edges if r['case']in cases and r['scale']==1))
    for name,data in [('各次',rows),('逐轴',axes),('分段',bands),('逐拍',ticks),('轮地',contacts),('短窗',pulses),
                      ('力矩边沿',edges),('目标保持',quality),('汇总',summary)]:
        e.table(out/(name+'.csv'),data)
    e.write(out/'核验.json',dict(rollouts=328+len(rows),results=summary,code={**versions(),
        **{k.name:e.sha(k)for k in sorted(Path(__file__).parent.glob('axle_*.py'))}},
        files={k.relative_to(out).as_posix():e.sha(k)for k in sorted(out.rglob('*'))if k.is_file()and k.suffix in ('.json','.csv','.npz')}))

if __name__=='__main__':report(*map(Path,sys.argv[1:]))

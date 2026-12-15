"""Equal-axis and equal-event summaries for the sensor-only experiment."""
import sys,json
from pathlib import Path
from collections import Counter
import numpy as np
from .encoder_run import real,FIT,require,sha,MANIFEST

def subset(row):
    return 'fit' if row['clip'] in FIT else 'D' if row['clip'].startswith('D') else 'C'

def rms(rows,key):
    vals=[float(v[key]) for v in rows if v[key]]
    if not vals:return None
    require(np.all(np.isfinite(vals)),key)
    return real.rms(np.asarray(vals))

def pooled(rows,keys):
    return {k:rms(rows,k) for k in keys}

def main(d):
    def read(k):return real.load_rows(d/(k+'.csv'))
    cfg=json.loads((d/'冻结.json').read_text())
    require(cfg['parent']==MANIFEST and tuple(cfg['fit'])==FIT and cfg['lag_ms']==dict(legs=1,imu=-1),'calibration changed')
    report=dict(model='P30W-C0-HW0D3',sealed=False,changed_dynamics=False,prior=MANIFEST,
                units=dict(hub='mm',clock='rad/s',window='rad/s',position='rad',time='ms'),
                sources={p.name:sha(p) for p in sorted(d.iterdir()) if p.name=='冻结.json' or p.suffix=='.csv'})
    report["D_cadence"]={x["clip"]:{k:float(v) if v else None for k,v in x.items() if k!="clip"} for x in read("姿态节拍")}
    for g,count in [('fit',2),('C',6),('D',4)]:
        def pick(k):return [v for v in read(k) if subset(v)==g]
        ax=pick('逐轴')
        label={x['axis']:x['kind'] for x in ax}
        require(len(ax)==19*count and len(label)==19 and len(set(x['clip'] for x in ax))==count,g)
        report[g]=obj={'clips':sorted(set(x['clip'] for x in ax))}
        for kind in ('leg','wheel','imu','imu_x','imu_y','imu_z'):
            def select(rows):return [r for r in rows if label[r['axis']]==kind or kind==r['axis']]
            part=select(ax)
            obj[kind]=p=pooled(part,('raw_pos_rmse','obs_pos_rmse','raw_rate_rmse','obs_rate_rmse','board_rads','raw_rads','obs_rads'))
            for k in ('rate_grid_error','q_grid_error'):
                p[k]=max([float(x[k]) for x in part if x[k]] or [None])
            clock=select(pick('时钟'))
            p['hz']=[fn(float(x['mean_hz']) for x in clock) for fn in (min,max)]
            p['max_gap_ms']=max(float(x['gap_ms']) for x in clock)
            p['available']=sum(int(x['use_20ms'])>0 for x in clock)
            p['events']=len(clock)
            p['lags']=dict(Counter(x['best_ms'] or 'missing' for x in clock))
            p['clock']=pooled(clock,('ms-1','ms-0.5','ms0','ms0.5','ms1','mean3','mean5','mean11'))
            diff=select(pick('差分'))
            p['window']={}
            for n in sorted(set(int(x['n']) for x in diff)):
                rows=[x for x in diff if int(x['n'])==n]
                valid=sum(int(x['valid']) for x in rows)
                over=sum(int(x['over_nearest']) for x in rows if x['over_nearest'])
                p['window'][n]=dict(**pooled(rows,('rads','mrad')),valid=valid,n=sum(int(x['windows']) for x in rows),
                                    over=over/valid if valid and kind in ('leg','wheel') else None)
        if g=='D':continue
        for stage in ('quiet','hold'):
            rows=[r for r in pick('闭合') if r['stage']==stage]
            require(len(rows)==count*4,'geometry')
            obj[stage]=a=pooled(rows,list(rows[0])[6:])
            a['fraction']=(a['observe']-a['raw'])/(a['board']-a['raw'])
            a['wave_reduction']=1.-a['observe_err']/a['raw_err']
        aux=pick('降频')
        require(len(aux)==4*count,'decimation')
        obj['coarse']=pooled(aux,list(aux[0])[2:])
        seeds=pick('相位')
        vals=[]
        for i in range(32):
            trial=[x for x in seeds if int(x['index'])==i]
            require(len(trial)==count,'sensitivity')
            vals.append(rms(trial,'rms'))
        obj['mesh_min_median_max']=np.percentile(vals,[0,50,100]).tolist()
    with (d/'汇总.json').open('x') as f:
        json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')
if __name__=='__main__':main(Path(sys.argv[1]))

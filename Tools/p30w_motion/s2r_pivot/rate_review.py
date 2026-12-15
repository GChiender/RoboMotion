"""Audit paired trajectory metrics and render the fixed diagnostic, with no implicit averaging of D1 duplicates."""
from pathlib import Path
import csv,sys
from .rate_roll import require,load,write,sha,DEV

def data(root,name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def eval_pair(rows,k):
    v=[float(r[k]) for r in rows]
    return dict(net=sum(v),abs_sum=sum(map(abs,v)),mae=sum(map(abs,v))/len(v))

def score(root):
    trajectories=data(root,'轨迹')
    win=data(root,'分窗')
    axes=data(root,'逐轴')
    totals=data(root,'汇总')
    require([len(c) for c in [trajectories,win,axes,totals]]==[14,140,2926,14],'rows')
    require(all(r['device']=='0' and r['simulated']=='1' and (r['series'] in DEV)==(r['aborted']=='1')
                and sha(root/r['source'])==r['digest'] for r in trajectories),'origin')
    for name in DEV:
        ids=[r['digest'] for r in trajectories if r['series']==name]
        require(len(ids)==2 and len(set(ids))==1,'slow replay')
    def idkey(r):return tuple(r[k] for k in ['series','branch','mode','event','phase'])
    index={}
    for row in axes:
        item=index.setdefault(idkey(row),{})
        require(row['axis'] not in item,'dup axis')
        item[row['axis']]=float(row['rmse'])
    for row in win+totals:
        v=index[idkey(row)]
        require(len(v)==19,'coverage')
        for k in ('leg','wheel','gyro'):
            value=v[row[k+'_name']]
            def group(n):return 'gyro' if n.startswith('gyro') else 'wheel' if n.endswith('foot_joint') else 'leg'
            require(value==float(row[k+'_max'])==max(z for n,z in v.items() if group(n)==k),'worst axis')
    require(len(index)==154,'extra rows')
    review={}
    for branch in ('full','sr9'):
        view={}
        for mode in ('base','fit'):
            cuts=[r for r in win if (r['series'],r['branch'],r['mode'])==('D',branch,mode)]
            total,=[r for r in totals if (r['series'],r['branch'],r['mode'])==('D',branch,mode)]
            v={}
            for phase in ('active','core','ramp','stop','start'):
                rows=[r for r in cuts if r['phase']==phase]
                require(len(rows)==4 and len(set(r['event'] for r in rows))==4,'event count')
                v[phase]=eval_pair(rows,'error_deg')
                if phase!='core':continue
                for item in rows:
                    require(float(item['input_low'])==float(item['input_high']) and
                           abs(float(item['input_low']))==1. and abs(abs(float(item['expected_avg']))-1.3)<1e-9 and
                           abs(float(item['expected_high'])-float(item['expected_low']))<1e-9,'not a plateau')
                for keys in ('D1','D2'):
                    sel=[r for r in rows if r['event'].startswith(keys)]
                    require(len(sel)==2,'unequal directions')
                    v[keys]=dict(rate_mae=eval_pair(sel,'bias')['mae'],angle_mae=eval_pair(sel,'error_deg')['mae'])
            v['residual']=float(total['error_deg'])-sum(v[k]['net'] for k in ('active','ramp','stop'))
            v['trajectory']={k:float(total[k]) for k in ('error_deg','yaw_rmse','leg_max','wheel_max','gyro_max','tilt_peak')}
            view[mode]=v
        a,b=view['base'],view['fit']
        worse=[m for m in a['trajectory'] if abs(a['trajectory'][m])<abs(b['trajectory'][m])]
        view['worse']=worse
        view['steady_improved']=b['D2']['rate_mae']<a['D2']['rate_mae']
        view['stop_improved']=b['stop']['mae']<a['stop']['mae']
        review[branch]=view
    require(review['full']['steady_improved'] and not review['full']['stop_improved'] and
        'yaw_rmse' in review['full']['worse'],'unexpected conclusion')
    return dict(results=review,passed=sum(int(r['passed']) for r in totals),windows_passed=sum(int(r['passed']) for r in win),
                new_sessions=0,independent_test=False,adopted=False,device=False,offline=True)
if __name__=='__main__':write(Path(sys.argv[2])/'审计.json',score(Path(sys.argv[1])))

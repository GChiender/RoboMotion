"""Post-hoc summaries plus a second check from raw velocity and sensor windows."""
import csv,json,math,sys
from pathlib import Path
import numpy as np


def require(ok):
    if not ok:raise ValueError('archive inconsistency')


def resume_check(q,ob,i,start):
    # 101 scheduler samples, each with its own 25-sample history => a union of 125 ticks.
    if i<124 or i-start<210 or i>=len(ob):return False
    for t in range(i-124,i+1):
        if math.hypot(q[t,7],q[t,8])>.01 or abs(q[t,12])>.05:return False
    return all(ob[t,6]==1 and ob[t,10]==1 and ob[t,11]==0 and ob[t,18]==0 and ob[t,19]==1
               for t in range(i-100,i+1))


def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def stat(rows,key):
    return sum(int(x[key]) for x in rows)


def summary(key,items):
    scored=[r for r in items if int(r['eligible'])]
    fields=dict(scope=key,pairs=len(items),triggered=stat(items,'triggered'),excited=stat(items,'excited'),
           full_pairs=len(scored),changed=sum(bool(r['first_change_ms']) for r in items))
    for col in ('old_over60','new_over60','old_resumed','new_resumed','old_lost','new_lost',
                'old_unserved','new_unserved','old_sensed_false_ticks','new_sensed_false_ticks'):
        fields[col]=stat(scored,col)
    for col in ('old_peak_nm','new_peak_nm','new_max_mm','new_turn_deg','new_true_stop_ms',
                'delta_max_mm','delta_turn_deg','delta_true_stop_ms'):
        fields[col]=max((float(r[col]) for r in scored),default=None)
    fields.update(peak_reduced=sum(float(r['delta_peak_nm'])<0. for r in scored),
                  stop_slower=sum(float(r['delta_true_stop_ms'])>0. for r in scored),
                  moved_more=sum(float(r['delta_max_mm'])>0. for r in scored))
    return fields


def collect(root):
    pairs=read(root/'成对.csv')
    group=[summary('all',pairs)]
    for key in ('group','model','kind','case'):
        for val in sorted({r[key] for r in pairs}):
            subset=[r for r in pairs if r[key]==val]
            group.append(summary(val,subset))
            if key=='group':
                for model in ('sr9','fit1'):
                    group.append(summary(val+'_'+model,[r for r in subset if r['model']==model]))
    counter=[]
    checks=[]
    for part in ('','复合','相移'):
        directory=root/part
        for r in json.loads((directory/'results.json').read_text()):
            folder=directory/r['name']
            d=json.loads((folder/'review.json').read_text())
            if d['start'] is None:continue
            with np.load(folder/'trace.npz',allow_pickle=False) as pack:
                q=np.vstack((pack['warm'][-1],pack['plant'][:,:13]))
                ob=pack['observations']
                tau=pack['torques']
            start=d['start']//20
            end=len(ob)
            for t0,t,since in d['restarts']:
                i=t//20
                valid=resume_check(q,ob,i,start)
                checks.append(dict(run=r['name'],start_ms=d['start'],at_ms=t,since_ms=since,
                                valid=int(valid),new=int('ramp8' in r['name']),phase=int(part=='相移')))
                end=min(end,i)
            if part=='相移':continue
            for i in range(start,end):
                if not ob[i,6]:continue
                span=q[i-24:i+1]
                v=np.hypot(span[:,7],span[:,8])
                g=abs(span[:,12])
                if np.max(v)>.01 or np.max(g)>.05:
                    counter.append(dict(run=r['name'],ms=i*20,age_ms=i*20-d['start'],
                          true_v_mm_s=float(1000.*v.max()),true_yaw_rate=float(g.max()),
                          max_v_at_ms=int((i-24+v.argmax())*20),max_yaw_at_ms=int((i-24+g.argmax())*20),
                          target_permitted=int(ob[i,17]),blocked=int(ob[i,7]),fault=int(ob[i,18])))
    prim=read(root/'恢复.csv')
    phase=read(root/'相移'/'相位.csv')
    require(len(checks)==len(prim)+stat(phase,'old_resumed')+stat(phase,'new_resumed'))
    require(sum(1-r['valid'] for r in checks)==sum(1-int(r['valid']) for r in prim)+stat(phase,'old_bad_resume')+stat(phase,'new_bad_resume'))
    require(len(counter)==stat(read(root/'逐次.csv'),'sensed_false_ticks'))
    return {'分组.csv':group,'停稳误判.csv':counter,'二次核验.csv':checks}


def main():
    dest=Path(sys.argv[1])
    for file,rows in collect(dest).items():
        if sys.argv[2]=='write':
            with (dest/file).open('x',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        else:
            require(read(dest/file)==[{k:str(v) if v is not None else '' for k,v in r.items()} for r in rows])
        print(file,len(rows))


if __name__=='__main__':main()

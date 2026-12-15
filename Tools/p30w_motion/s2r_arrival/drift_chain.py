"""Summarize alarm clock, causal observations and verified held commands on the three failures."""
from pathlib import Path
import sys
import numpy as np
from s2r_frontier import transfer as tx,audit
from s2r_mission.branch import m,read,csv_out,require

def run(o,source,out):
    maps,_,spec=tx.setup(o)
    j=o/'视觉/接近串联01/screen'
    curves=[];events=[]
    for row in read(source.with_suffix('.csv')):
        if row['threshold']!='3.5':continue
        site=row['site']
        record=m.load(j/f'sync100/late/{site}_sr9_normal.json')
        rows,_,_,_,_,_=audit.audit((o,j,maps,spec['noise'],(site,'sr9','sync100'),record))
        b,=rows
        base=j.parent/b['path'];other=source/row['path']
        require(m.sha(base)==b['trace']==row['reference'] and m.sha(other)==row['trace'],'witnesses')
        cut=int(row['first_ms'])//20
        with np.load(base) as tr:
            cmd=tr['command'];start=np.flatnonzero(abs(cmd[:cut]).max(1)>1.e-10)[-1]+1
            require(not cmd[start:].any(),'unexpected move')
            ob=tr['observations'];step=int(ob[start,1]);ref=ob[start,4]
            h=m.load(base.with_name('review.json'))['tasks'][step][2]
            initial=np.rad2deg(np.angle(np.exp(1j*(h-ref))))
            when=int(b['review_ms'])
            alarm=b['drift_alarm']
            check=int(alarm) if alarm else when
            err=lambda a:np.rad2deg(np.angle(np.exp(1j*a)))
            events.append(dict(site=site,step=step+1,start_ms=start*20,initial_error_deg=initial,
                       first_ms=cut*20,monitor_ms=alarm,alarm_source_ms=b['alarm_source'],
                       alarm_deg=b['alarm_bound_deg'],alarm_actual_deg=b['true_deg'],alarm_actual_mm=b['true_mm'],
                       review_ms=when,reason=b['reason'],at_check_ms=check,
                       at_check_error_deg=err(h-ob[check//20,4]),at_check_drift_deg=err(ob[check//20,4]-ref),
                       terminal_drift_deg=err(ob[-1,4]-ref),old_trace=row['reference'],new_trace=row['trace']))
        for label,f in [('screen',base),('candidate',other)]:
            with np.load(f) as tr,np.load(f.parent.parent/'hold.npz') as ho:
                ob=tr['observations'];cmd=tr['command'];mit=tr['mit'];v=ho['clock'][160:,5:9];cap=ho['clock'][160:,1:5]
                for i in range(start,min(len(cmd),len(tr['command']) if label=='screen' else when//20+51)):
                    if cmd[i].any():break
                    curves.append(dict(site=site,version=label,ms=i*20,step=1+int(ob[i,1]),zero=1,
                            max_wheel_pos=abs(cap[i]).max(),gyro=ob[i,5],heading_deg=err(ob[i,4]),
                            target_error_deg=err(h-ob[i,4]),drift_deg=err(ob[i,4]-ref),
                            **{f'wheel{k}':v[i,k] for k in range(4)},**{f'effort{k}':mit[i,-4+k,2] for k in range(4)}))
    require(len(events)==3,'inventory')
    out.mkdir()
    csv_out(out/'中止溯源.csv',events);csv_out(out/'关停过程.csv',curves)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))

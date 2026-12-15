"""Reconstruct all four standard REVIEW decisions from the integrated traces."""
import json,sys
from .context import HERE
from .grade import prior,plan
from .experiment import load,require,sha
from s2r_coasting import inspect_stop

def failures():
    design=plan('matrix')
    require(load(HERE/'三维/设计.json')==design,'matrix')
    rows=[]
    for row in prior.read(HERE/'核验/任务.csv'):
        if row['batch']!='standard' or row['name']!='medium' or row['passed']=='1':continue
        p=HERE/row['source'];log=p.with_name('review.json')
        require(p.resolve()==p and p.is_relative_to(HERE/'三维') and sha(p)==row['trace'] and sha(log)==row['log'],'trace')
        doc=load(log)
        diag=load(p.parent.parent/'monitor.json')
        stamp=diag['first_alarm']
        b=doc['geometry'][-1]
        g=b['result']
        r=dict(site=row['site'],kind=row['kind'],reason=row['reason'],accepted=int(row['signed']),steps=int(row['steps']),
          geometric_ms=b['ms'],goal=b['goal'],error_deg=g['error_deg'],padded_deg=g['error_deg']+g['yaw_pad_deg'],
          padded_mm=1000*(g['error_m']+g['position_pad_m']),allowed=g['allow'],motion_alarm_ms=stamp,trace=row['trace'])
        require(g['allow']==(r['padded_deg']<=5 and r['padded_mm']<=80),'arrival')
        if row['reason']=='geometry_outside_arrival':
            require(not r['allowed'] and g['reason']=='outside_arrival','veto')
        if stamp is not None:
            require(diag['alarm']=='rotation' and diag['trace']==row['trace'],'alarm')
            obs,cmd,*_,yaw=inspect_stop.motion(p,doc)
            scans=inspect_stop.scans(p.parent.parent,design['cases']['standard']['cfg']['maps'][row['site']],
                obs,yaw,inspect_stop.final_zero(cmd),stamp,'drift_rotation')
            last=scans[-1]
            r.update(previous_bound_deg=scans[-2]['watch_bound_deg'],bound_deg=last['watch_bound_deg'],
                     simulated_delta_deg=last['truth_stamp_change_deg'],observed_delta_deg=last['watch_change_deg'])
        if row['reason']=='drift_rotation':require(stamp is not None,'missing alarm')
        rows.append(r)
    require(len(rows)==4,'scope')
    return dict(device=False,scope='standard medium',failures=rows)

if __name__=='__main__': print(json.dumps(failures(),indent=2,allow_nan=False))

"""Descriptive checks after the one-second windows were inspected."""
import numpy as np
from .phase_math import drift, predict


def collect(rows):
    source={}
    summaries=[]
    transfers=[]
    for a in rows:
        if a['n']==50 and a['axis'] in ('RR','diagonal'):
            source.setdefault((a['event'],a['axis'],a['field']),[]).append(a)
    for (name,axis,field),r in source.items():
        if [v['index'] for v in r]!=list(range(len(r))):
            raise ValueError('noncontiguous bins')
        leg=[v['angle'] for v in r]
        wheel=[v['wheel_angle'] for v in r]
        pair=np.asarray(wheel)-leg
        summaries.append(dict(event=name,axis=axis,field=field,n=len(r),
             mean_z=np.mean([v['command_z'] for v in r]),first=leg[0],last=leg[-1],
             leg_drift=drift(leg),three_drift=drift([v['three_angle'] for v in r]),
             wheel_drift=drift(wheel),abs_diff=np.mean(abs(pair-np.rint(pair))),
             max_diff=max(abs(pair-np.rint(pair))),first_rmse=np.sqrt(r[0]['mse']),last_rmse=np.sqrt(r[-1]['mse'])))
        d={'D2L':'D1L','D2R':'D1R','C184':'D1R'}.get(name)
        if not d:
            continue
        slope=drift([v['angle'] for v in source[d,'RR','feedback']])
        blind=[dict(r[0],angle=0.)]+r[1:]
        transfers.append(dict(source=d,event=name,axis=axis,field=field,n=len(r)-1,
           start_ns=r[1]['start_ns'],end_ns=r[-1]['end_ns'],slope=slope,initial=leg[0],
           rmse=np.sqrt(np.mean([v['mse'] for v in r[1:]])),
           first_only=np.sqrt(predict(r,0.)),drift_only=np.sqrt(predict(blind,slope)),
           both=np.sqrt(predict(r,slope)),reversed=np.sqrt(predict(r,-slope))))
    return summaries,transfers

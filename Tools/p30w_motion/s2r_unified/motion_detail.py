"""Partition D's continuous drift; only the outside endpoints use the historical held clock."""
import numpy as np
from s2r_crossdepth.phase_run import require, MS
from s2r_passage.ground_math import span
from .motion import arc

def segments(tag,r,a,grid,z,parts,metrics,legacy):
    bounds=[a['t'][0]]
    labels=[]
    for (clip,on,off),score in zip(parts,metrics,strict=True):
        at=score['mit_ns']
        require(clip==score['clip'],'labels')
        bounds.extend([on,on+400*MS,off,at,at+400*MS])
        labels.extend((clip,p) for p in ('before','start','drive','release','brake'))
    labels.append(('D10','tail'))
    bounds=np.array([*bounds,a['t'][-1]],dtype=np.int64)
    it=r['raw_imu_send_ns']
    ix=span(it,bounds[0],bounds[-1],10*MS)
    obs=bounds.copy()
    obs[[0,-1]]=it[it.searchsorted(bounds[[0,-1]],'right')-1]
    actual=arc(it[ix],r['raw_imu'][ix,6:10],obs)
    sim=arc(grid,z['history'][:,[4,5,6,3]],bounds)
    errors=sim-actual
    require(abs(errors.sum()-legacy['yaw_end_deg'])<1e-8,'D endpoint drift')
    for row,x,y in zip(metrics,actual[4::5],sim[4::5],strict=True):
        require(abs(row['brake_real']-x)<1e-8 and abs(row['brake_sim']-y)<1e-8,'matched brake')
    total=np.cumsum(errors)
    return [dict(**tag,clip=clip,phase=phase,start_ns=bounds[i],end_ns=bounds[i+1],
             imu_start_ns=obs[i],imu_end_ns=obs[i+1],duration_ms=(bounds[i+1]-bounds[i])/MS,
             observed_deg=actual[i],sim_deg=sim[i],delta_deg=errors[i],cumulative_deg=total[i])
            for i,(clip,phase) in enumerate(labels)]

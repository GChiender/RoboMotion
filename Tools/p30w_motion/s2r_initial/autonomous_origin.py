"""Audit differences in initial state vs shaped commands on an identical timebase."""
from pathlib import Path
import sys
import numpy as np
from .autonomous import require,csv_out,MS,rms,L,W


def active_ms(z,edge):
    v=z['walking']
    t=z['ticks']
    after=(t>=edge)&(t<edge+1_000*MS)
    rise=v & ~np.r_[True,v[:-1]]
    require(np.sum(rise&after)==1,'activation not isolated')
    return (t[rise&after][0]-edge)/MS


def run(root):
    rows=[]
    for src in ['D1','D2']:
        a=dict(np.load(root/'复验'/(src+'_reset_0.npz')))
        for h in ['reset','idle','recent','all']:
            b=dict(np.load(root/'复验'/(src+'_'+h+'_0.npz')))
            np.testing.assert_array_equal(a['board'],b['board'])
            for j,(lo,hi) in enumerate(a['edges']):
                index=np.searchsorted(a['board'],lo)
                use=(a['ticks']>=lo)&(a['ticks']<hi)
                k=np.searchsorted(b['ticks'],a['ticks'][use]+5*MS)-1
                dt=b['ticks'][k]-a['ticks'][use]
                require(max(abs(dt))<10000,'unaligned ticks')
                delta=b['predict'][index]-a['predict'][index]
                u=b['shaped'][k]-a['shaped'][use]
                prev=(b['ticks']<lo)&(b['ticks']>=lo-2000*MS)
                rows.append(dict(group=src,side='LR'[j],mode=h,
                  after_edge_ms=(a['board'][index]-lo)/MS,walking_rise_ms=active_ms(b,lo),
                  prior_walk_ticks=sum(b['walking'][prev]),prior_ticks=sum(prev),
                  max_tick_delta_ns=max(abs(dt)),shaped_max_abs=np.max(abs(u)),
                  changed_mode_ticks=sum(b['walking'][k]!=a['walking'][use]),
                  changed_inputs=sum(b['request_idx'][300:][k]!=a['request_idx'][300:][use]),
                  leg_delta=rms(delta[L]),wheel_delta=rms(delta[W]),
                  gyro_delta=rms((b['sim']-a['sim'])[index,7:10]),
                  sim_early_error=rms((b['predict']-b['actual'])[index:index+50,W])))
    csv_out(root/'起点.csv',rows)


if __name__=='__main__':run(Path(sys.argv[1]))

"""Descriptive split of wheel-speed residuals. Does not invoke the selector or tune a lag."""
import numpy as np
from s2r_sweep.clock_review import table
from s2r_jointpatrol import turn_score as prior
from s2r_prefix import turns
from .coast_run import require,sim
from . import coast_run as runner, coast_select as select, coast_measure as meas
from s2r_jointpatrol.turn_clock import MS


def partition(er,old,cmd,base,total):
    """Symmetric decomposition of squared speed error, weighted over the full horizon."""
    if not (er.ndim==1 and er.shape==old.shape==cmd.shape==base.shape and
            0<len(er)<=total and np.isfinite([er,old,cmd,base]).all()):
        raise ValueError('wheel support')
    command=np.dot(er+old,cmd-base)/total
    tracking=np.dot(er+old,(er-cmd)-(old-base))/total
    change=np.sum(er*er-old*old)/total
    np.testing.assert_allclose(command+tracking,change,atol=1e-12,rtol=1e-10)
    return dict(delta_mse=change,command_part=command,tracking_part=tracking,
                command_rmse=prior.rms(cmd),tracking_rmse=prior.rms(er-cmd),speed_rmse=prior.rms(er),
                command_bias=cmd.mean(),tracking_bias=(er-cmd).mean(),speed_bias=er.mean())


def run(path,dest,phases):
    candidate=select.validate(path,dest)
    _,raw,args,labels=sim.archive('D12')
    times=args['t'][1:]
    groups=phases(times,*turns.segments(raw,args))
    groups.append(('total','all',np.ones_like(times,dtype=bool)))
    effects={(r['after'],r['event'],r['phase']):float(r['delta_mse'])
        for r in meas.read(dest/'D分解.csv') if r['signal']=='rr' and r['before']=='base'}
    rows=[]
    ages=None
    old=base=None
    for arm in runner.arms(candidate):
        z=prior.records(path,'D12',arm)
        obs=meas.joined(raw,args,z)
        # Use the latest simulated MIT publication, with its existing paired board publication.
        tick=obs['ticks']
        k=tick.searchsorted(times,'right')-1
        measured=raw['raw_target_send_ns'][obs['k'][k]]
        current=np.c_[times-tick[k],times-measured]/MS
        require(k.min()>=0 and current.min()>=0 and current.max()<=10 and
                np.max(abs(obs['offset'][k]))<=1,'unpaired or stale wheel MIT')
        e=(obs['sim']-obs['actual'])[1:,12:]
        c=obs['mit'][k,12:,1]
        if arm=='base':ages,old,base=current,e,c
        np.testing.assert_array_equal(ages,current)
        for a,wheel in enumerate(args['names'][12:]):
            accum=np.zeros(3)
            for event,phase,m in groups:
                result=partition(e[m,a],old[m,a],c[m,a],base[m,a],len(m))
                contribution=np.array([result[q] for q in ('delta_mse','command_part','tracking_part')])
                if phase=='all':
                    np.testing.assert_allclose(accum,contribution,rtol=1e-10,atol=1e-12)
                else:accum+=contribution
                if a==3 and (arm,event,phase) in effects:
                    np.testing.assert_allclose(effects[arm,event,phase],result['delta_mse'],atol=1e-12)
                rows.append(dict(arm=arm,axis=wheel,event=event,phase=phase,frames=int(m.sum()),
                                 min_sim_age_ms=ages[m,0].min(),max_sim_age_ms=ages[m,0].max(),
                                 min_real_age_ms=ages[m,1].min(),max_real_age_ms=ages[m,1].max(),
                                 sim_speed=obs['sim'][1:,12+a][m].mean(),
                                 real_speed=obs['actual'][1:,12+a][m].mean(),
                                 sim_target=z['mit'][k[m],12+a,1].mean(),
                                 real_target=(z['mit'][k[m],12+a,1]-c[m,a]).mean(),**result))
    table(dest,'D轮速拆分',rows)
    return len(rows)

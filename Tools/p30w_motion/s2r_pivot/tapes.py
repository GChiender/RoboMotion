"""Use board-time command publications, with the existing SR9 per-joint delivery delays."""
import numpy as np
from s2r_prefix.edge_probe import held
from s2r_coasting.brake_sim import MS
def combined(t,delay,bound,sim,tx,u,arm):
    if (arm not in ('all','legs','wheels','free') or sim.shape!=(len(t),16,6)
        or not np.isfinite(sim).all() or not len(tx) or np.any(np.diff(tx)>4*MS)
        or t[-1]>tx[-1] or bound<tx[0] or bound>t[-1]):
        raise ValueError('tape range')
    raw=held(tx,u,t,delay)
    pub=tx[tx.searchsorted(t[:,None]-delay,'right')-1]
    j=np.arange(16)
    allowed={'all':j>=0,'legs':j<12,'wheels':j>=12,'free':j<0}
    return np.where(((pub>=bound)&allowed[arm])[:,:,None],raw,sim)

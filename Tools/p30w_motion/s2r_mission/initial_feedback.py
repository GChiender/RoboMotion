"""CR2 local diagnostic. Exchange complete simulated six-field MIT streams after delays."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from s2r_provenance import drive_gate
from . import initial_run as r
from .initial_run import c,prior
from .initial_verify import strict

ORD = 23
CUT = 1797054795969334855
MODES = ('full','agree','history')


def branch(inputs,par,z,mode,tape=None):
    raw,b = c.s.state.source(inputs,'CR2')
    order = [list(raw['joint_names']).index(k)for k in z['axes']]
    subset = strict(raw,CUT)
    record = []
    held = c.s.e.held

    def replace(*args):
        actual = held(*args) if tape is None else tape[len(record)].copy()
        record.append(actual.copy())
        return actual

    def once(predictor):
        with patch.object(c,'NAMES',[mode]),patch.object(c,'predict',predictor), \
                patch.object(c.s.e,'held',replace):
            return c.closed(subset,CUT,int(b['edges'][0,0]),order,
                            int(b['board'].searchsorted(CUT)),[c.s.Reset()],z['R'])
    if mode == 'agree':
        with drive_gate.experiment():
            prediction = once(prior.predictor(par,'C',[]))
    else:
        with r.model(par,'C',[]):
            prediction = once(c.predict)
    c.require(len(record)==400,'control tape length')
    return prediction['sim'][0],prediction['mit'][0],np.stack(record)


def run(inputs,old,out):
    r.configure()
    r.validate(inputs,old,out)
    par = c.load(old.parent/'坡度辨识01/冻结.json')['estimate']
    previous = old/'一致性/复验'
    prior_row = next(x for x in c.read(previous/'轨迹.csv')if x['segment']=='CR2')
    c.require(c.sha(previous/'CR2.npz') == prior_row['sha256'],'previous archive')
    with np.load(out/'复验/CR2.npz') as f, np.load(previous/'CR2.npz') as g:
        z, other = dict(f),dict(g)
    np.testing.assert_array_equal(z['truth'],other['truth'])
    c.require(z['start'][ORD]==other['start'][ORD]==CUT,'wrong window')
    target = z['truth'][ORD,:,12:,1]
    closed = {mode:branch(inputs,par,z,mode)for mode in MODES}
    for mode,(state,mit,tape) in closed.items():
        prior_z = other if mode=='agree' else z
        idx = list(prior_z['models']).index(mode)
        np.testing.assert_array_equal(state,prior_z['sim'][ORD,idx])
        np.testing.assert_array_equal(mit,prior_z['mit'][ORD,idx])
    rows = []
    states = np.empty((3,3,11,42))
    for i,start in enumerate(MODES):
        for j,cmd in enumerate(MODES):
            state,_,applied = branch(inputs,par,z,start,closed[cmd][2])
            np.testing.assert_array_equal(applied,closed[cmd][2])
            if i==j:
                np.testing.assert_array_equal(state,closed[cmd][0])
            states[i,j] = state
            for k in range(10):
                e = state[1+k,38:42]-target[k]
                rows.append(dict(initial=start,mit=cmd,time_ms=(k+1)*20,
                                 rmse_rad_s=c.RMS(e),**dict(zip(['FL','FR','RL','RR'],e.tolist()))))
    kwargs = dict(labels=MODES,cutoff=CUT,sim=states,truth=target,
                  issued=np.stack([v[1]for v in closed.values()]),
                  held=np.stack([v[2]for v in closed.values()]))
    with (out/'CR2干预.npz').open('xb') as f:
        np.savez_compressed(f,**kwargs)
    c.csv_out(out/'CR2驱动互换.csv',rows)


if __name__=='__main__':
    *files,old,out = map(Path,sys.argv[1:])
    run(tuple(files),old,out)

"""Countercheck termination only. Keep the same frozen camera veto, motion, and physical scene."""
from pathlib import Path
import sys
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import tape
from .collate import read,load,write,require,csv_out,sha


def sustained(history):
    return len(history)>=102 and all(history[-102:])


class Later(tape.sim.Conservative):
    def __init__(self,*args):
        super().__init__(*args)
        self.record=[]

    def observe(self,*args):
        super().observe(*args)
        self.record.append(self.stop)
        self.stop=sustained(self.record)


def one(job):
    job,src=job
    with patch.object(tape.sim,'Conservative',Later):
        r=tape.run(job)
    folder=job[2][0]/r['folder']
    old=src/r['folder']
    name=load(old/'case.json')['name']
    with np.load(folder/name/'trace.npz') as z,np.load(old/name/'trace.npz') as y:
        n=len(y['plant'])
        for key in ['plant','mit','requested','command','observations','pairs','forces','torques','warm']:
            np.testing.assert_array_equal(y[key],z[key][:len(y[key])])
        still=tape.physical(np.vstack([z['warm'][-1],z['plant'][:,:13]]))
        first=np.flatnonzero(still[r['trigger']//20+1:])+r['trigger']//20+1
        first=first[first>r['trigger']//20+25][0]
        r.update(prior_n=n,terminal_n=len(z['plant']),additional_ms=20*(len(z['plant'])-n),
                 needed_ms=max(0,int(first-n)*20),prior_stable=int(still[n]),
                 last_two_seconds=int(still[-101:].all()),reopened=int((~still[first:]).any()))
    return r


def main(cam,maps,src,dest):
    tape.offline()
    cfg=load(src/'design.json')
    require(sha(maps)==cfg['maps'] and sha(cam/'SHA256SUMS')==cfg['camera'] and
            sha(Path(tape.__file__))==cfg['code'],'inputs')
    data=load(maps)
    dest.mkdir()
    write(dest/'experiment.json',dict(code=sha(Path(__file__)),design=sha(src/'design.json'),seconds=2))
    jobs=[((cam,int(x['seq']),(dest,x['site'],data[x['site']],x['model'],x['mode'],'camera'+x['seq'])),src)
             for x in read(src/'接入.csv')]
    with ProcessPoolExecutor(max_workers=7) as pool:
        results=list(pool.map(one,jobs))
    csv_out(dest/'复验.csv',results)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))

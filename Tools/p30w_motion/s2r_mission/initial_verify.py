"""Counter-order proof using strict raw prefixes without access to later packets."""
import sys
from pathlib import Path
import numpy as np
from . import initial_run as r
from .initial_run import c,NAMES


def strict(raw, at):
    result = {}
    for k in ('state','imu','target','cmd'):
        key = k+'_board_ns'
        ix = raw[key] < at
        result[k] = raw[k][ix].copy()
        result[key] = raw[key][ix].copy()
    return result


def task(job):
    inputs, folder, row, par = job
    tag = row['segment']
    fp = folder/(tag+'_initial.npz')
    c.require(c.sha(folder/row['file'])==row['sha256'] and c.sha(fp)==row['initial'],'archive')
    with np.load(folder/row['file']) as f, np.load(fp) as h:
        z, features = dict(f),dict(h)
    raw,b = c.s.state.source(inputs,row['source'])
    order = [list(raw['joint_names']).index(k)for k in z['axes']]
    resets = [c.s.Reset()for _ in NAMES]
    rows = []
    with r.model(par,tag[0],rows):
        for i in reversed(range(len(z['start']))):
            at = int(z['start'][i])
            out = c.closed(strict(raw,at),at,int(b['edges'][0,0]),order,
                           int(b['board'].searchsorted(at)),resets,z['R'])
            for k,v in rows.pop().items():
                np.testing.assert_array_equal(v,features[k][i])
            for k in ('aux','frame'):
                y = out.pop(k)
                if k=='aux':
                    np.testing.assert_array_equal(y[:,:40,:,0].mean(1),z['normal'][i])
                if z['step'][i]>=0:
                    np.testing.assert_array_equal(y[:,z['step'][i]],z[k][i])
            for k,x in out.items():
                np.testing.assert_array_equal(x,z[k][i])
    return tag,len(z['start'])*len(NAMES)


def verify(inputs, old, out):
    r.validate(inputs,old,out)
    c.require(c.load(out/'复验.json')['lock']==c.sha(out/'冻结.json'),'review lock')
    par = c.load(old.parent/'坡度辨识01/冻结.json')['estimate']
    jobs = [(inputs,out/phase,row,par)for phase in ('开发','复验')
            for row in c.read(out/phase/'轨迹.csv')]
    with c.ProcessPoolExecutor(max_workers=7,initializer=r.configure)as pool:
        results = list(pool.map(task,jobs))
    total = sum(n for _,n in results)
    c.require(total==330*len(NAMES),'count')
    for k,n in results:
        print(k,n)
    print(total,'identical')


if __name__=='__main__':
    *files,old,out = map(Path,sys.argv[1:])
    verify(tuple(files),old,out)

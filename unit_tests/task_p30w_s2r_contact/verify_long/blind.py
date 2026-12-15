"""Scrub every measured IMU, target and feedback value before invoking autonomous and transfer."""
from pathlib import Path
import numpy as np
import json,sys,hashlib
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from s2r_contact import full,transfer
from s2r_transfer import timed
base,raw,old,dest=map(Path,sys.argv[1:])
read=timed.load_raw
config=json.loads((base/'整段核验/plan.json').read_text())['configs']
locked=json.loads((base/'整段辨识/frozen.json').read_text())
config['duration']=(locked['wheel'],locked['legs'])

def blank(path):
    d=read(path)
    for name in ('state','imu','target'):
        d[name].fill(0.)
    d['imu'][:,9]=1.
    return d

def one(job):
    src,r=job
    fn=r['file']
    assert hashlib.sha256((src/fn).read_bytes()).hexdigest()==r['sha256']
    key=r['key']
    group=r['group']
    # Rename the variant only to avoid comparing the deliberately scrubbed real_angle field in original.
    with patch.object(timed,'load_raw',blank):
        if 'base' in r:
            altered=transfer.one((raw,None,dest,group,r['base'],'blank_'+key,r['params']))
        else:
            altered=full.autonomous((raw,old,dest,group,'blank_'+key,*config[key]))
    with np.load(src/fn) as ref,np.load(dest/altered['file']) as masked:
        assert ref.files==masked.files and not np.any(masked['real_angle']) and np.any(ref['real_angle'])
        for field in ref.files:
            if field!='real_angle':np.testing.assert_array_equal(ref[field],masked[field])
        t=ref['sensor_tick']
        assert np.all(t[1:,0]-t[1:,1]==4) and np.all(t[1:,0]-t[1:,2]==10)
        assert len(t)==sum(ref['fired'])
        assert ((ref['tick_ns'][ref['fired']]-ref['board'][0])==500000*t[:,0]).all()
        return dict(source=fn,checked=[k for k in ref.files if k!='real_angle'],n=len(t),sim=len(ref['sim']))

if __name__=='__main__':
    jobs=[]
    for folder in ('整段核验','整段辨识','整机迁移'):
        src=base/folder
        for r in json.loads((src/('scores.json' if folder=='整机迁移' else 'policy.json')).read_text()):
            jobs.append((src,r))
    assert len(jobs)==30
    results=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(one,jobs):
            print(row['source'],row['n'],flush=True)
            results.append(row)
    (dest/'blind.json').write_text(json.dumps(results,indent=2))

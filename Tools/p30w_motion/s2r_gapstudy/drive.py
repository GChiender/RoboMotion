"""After the crossing, place the IMU timing event during steady forward travel."""
import csv,sys
from pathlib import Path
from contextlib import contextmanager,nullcontext
from unittest.mock import patch
import numpy as np
from s2r_unified import resume,expand,run
from . import trial

JOBS=[(s,'pauseC') for s in run.SITES]
base=trial.intervention

def window(command):
    a,b,c=command.T
    good=(a>.11)&(abs(b)<=.05)&(abs(c)<=.05)
    eligible=np.flatnonzero(np.convolve(good.astype(int),np.ones(10),mode='valid')==10)
    if not len(eligible):raise ValueError('no forward motion')
    return int(eligible[0]+5)

def baseline(s):
    root=run.HOME/'恢复'
    with (root/'巡检/等帧.csv').open(encoding='utf-8-sig') as f:
        row,=[r for r in csv.DictReader(f) if r['site']==s and r['profile']=='pauseC']
    p=root/'试验/pauseC/4/ok'/s/row['source']
    run.require(run.sha(p)==row['trace'],'changed trace')
    return p

def event(s,tag):
    p=baseline(s)
    with np.load(p) as f:i=window(f['command'])
    row=base(s,tag)
    row.update(first=i*20_000_000+row['phase_ns'],control=run.sha(p))
    row.update(last=row['first']+row['host_gap'])
    return row

@contextmanager
def scope(s):
    prev=run.registration
    def pins():
        return dict(**prev(),drive=run.sha(Path(__file__)),appendix=run.sha(trial.HERE/'drive.md'))
    with patch.object(run,'registration',pins),patch.object(trial,'intervention',event),trial.context(s,'imuGap'),patch.object(trial.long,"scope",nullcontext),expand.scope(s,'pauseC'):
        yield

if __name__=='__main__':
    root,s,k=sys.argv[1:]
    run.require((s,k) in JOBS,'control')
    with scope(s):resume.execute(Path(root),s,k)

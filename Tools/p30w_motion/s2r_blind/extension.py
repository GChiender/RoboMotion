"""Post-hoc entry-bay alternative. World-space crossings are kept independent of the start."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import sys
from . import runs
from .runs import require,world,run,entry,sha,HERE
BASE=runs.design
BASE_JOB=runs.job
LIMIT=entry.limit
FRESH=('jitter','open')

def cases(shift):
    return ('early','late','after','wall','clear')+FRESH if shift else FRESH

def moved(cmd,pose,start,home):
    if list(start)!=list(home):return cmd
    return LIMIT('slow',(pose[0]+1.2-home[0],pose[1]),(1.2,4.),cmd)

def design(shift):
    cfg,model=BASE()
    cfg['home']=[1.,4.] if shift else [1.2,4.]
    cfg['files'].update({p.name:sha(p) for p in (Path(__file__),HERE/'候位计划.md')})
    cfg['jobs']=[[s,k,a] for k in cases(shift) for s in run.SITES for a in world.ARMS]
    for s in run.SITES:
        require(cfg['maps'][s]['start']==[1.2,4.],'source')
        cfg['maps'][s]['start']=cfg['home']
        seed=sha256(('blind-novel-v1-'+s).encode()).digest()
        t=733+2*seed[0]
        for k in FRESH:
            covered=k=='jitter'
            cfg['conditions'].setdefault(k,{})[s]=dict(cfg['conditions']['early'][s],
                condition=k,start=t,side=-cfg['conditions']['early'][s]['side'],width=13+seed[1]%20,
                tone=80+seed[2]%51,shade=387+seed[3] if covered else -1,
                lift=1613+seed[4]*3 if covered else -1,
                distance=.643+seed[5]*.00045)
    return cfg,model

def job(args):
    home=args[2]['home']
    def limit(arm,pose,start,cmd):
        require(arm=='slow','arm')
        return moved(cmd,pose,start,home)
    with patch.object(entry,'limit',limit):
        return BASE_JOB(args)

def launch(dest,n,shift,subset=None):
    with patch.object(runs,'design',lambda:design(shift)),patch.object(runs,'job',job):
        runs.launch(dest,n,subset)

if __name__=='__main__':
    out,n=sys.argv[1:3]
    if len(sys.argv)>3:
        mode=sys.argv[3]
        require(mode in ('bay','new'),'mode')
        launch(Path(out),int(n),mode=='bay',[sys.argv[4:]] if len(sys.argv)>4 else None)
    else:
        for folder,shift in [('候位',True),('新时刻',False)]:
            launch(Path(out)/folder,int(n),shift)

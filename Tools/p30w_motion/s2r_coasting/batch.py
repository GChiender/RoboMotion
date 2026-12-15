"""Run complete paired trajectory trials, retaining raw standing targets."""
from . import trial,blend
from .trial import HERE,OLD,config,study,require,read,write,load,sha,CLEAR,DEV,TEST,Path,patch
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,sys

def sources():
    return {f.relative_to(HERE.parents[2]).as_posix():sha(f) for f in
            [Path(__file__),Path(blend.__file__),HERE/'切换计划.md']}

def run(args):
    root,cfg,model,t=args
    site,mode,kind=t
    work=root/site[0]/mode
    history=[]
    orig=trial.sim.setup
    def prepare(*args,**kwargs):
        w,p=orig(*args,**kwargs)
        blend.attach(w,blend.LENGTH[mode],history)
        return w,p
    if mode=='base':rec=study.timed((work,model,cfg,site,kind,'lookout'))
    else:
        with patch.object(trial.sim,'setup',prepare):rec=study.timed((work,model,cfg,site,kind,'lookout'))
        f=work/kind/'lookout'/(site+'-raw.npz')
        with f.open('xb') as fh:np.savez_compressed(fh,leg=np.asarray(history))
        require(len(history)>0,'inputs missing')
    print('DONE',site,mode,kind,rec['record']['trace'][:8],len(history),flush=True)
    return rec

def setup(stage):
    if stage=='dev':
        return {k:config(k) for k in 'ST'},[(s,mode,CLEAR) for s in DEV for mode in blend.LENGTH]
    if stage=='test':
        return {'T':config('T')},[(s,load(HERE/'切换选择.json')['mode'],CLEAR) for s in TEST]
    raise ValueError(stage)

def launch(out,cfgs,tasks,n,extra=None):
    pins=dict(sources=sources(),extra=extra)
    with patch.object(trial,'run',run):
        trial.launch(out,cfgs,tasks,n,pins)
    require(sources()==pins['sources'],'changed')

if __name__=='__main__':launch(Path(sys.argv[1]),*setup(sys.argv[2]),int(sys.argv[3]))

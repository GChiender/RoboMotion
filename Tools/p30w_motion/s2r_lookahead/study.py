from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from unittest.mock import patch
import sys
from s2r_coasting import trial,held,world
from s2r_coasting.trial import study,sha,read,load,write,require,save
from s2r_detour import restart
from . import guard
OLD=trial.OLD.parent/'停车响应01'
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_lookahead/main'
PIN='d0af09bff7a06f175f47fd020d90544d32f324e62f16821b5fc2ddc4d27eaa4f'
Base=restart.Reconfirm
def adapter():
    stop=guard.Stop()
    class Watch(Base):
        def tick(self,t,stopped,**kw):
            r=super().tick(t,stopped,**kw)
            cam=self.run.camera
            v=cam.visual
            resumed='RESUME' in r['effects'] and r['proof']=='relocalized'
            ok=bool(r['current_clear'] and not v['block'] and cam.clear and not self.run.monitor.fault)
            fresh=bool(0<=t-r['range_ms']<=100 and 0<=v['age_ms']<=230)
            allow=stop.sample(t,float(r['observation'][2]),bool(stopped),ok,fresh,resumed)
            r.update(upstream=r['permit'],look=stop.state,watch_since=stop.since,range_age=t-r['range_ms'],
                frame_age=v['age_ms'],serial=v['serial'],clear_pair=ok,valid_pair=fresh)
            r['permit']=r['permit'] and allow
            return r
    return Watch

def config():
    p=OLD/'留图/设计.json'
    require(sha(OLD/'SHA256SUMS')==PIN and sha(p)+'  留图/设计.json' in (OLD/'SHA256SUMS').read_text().splitlines(),'parent')
    cfg=load(p)['plans']['U']
    require(cfg==held.freeze()[0]['U'],'frozen parent')
    return cfg

def job(args):
    root,config,model,key=args
    with patch.object(restart,'Reconfirm',adapter()):
        r=study.timed((root,model,config,*key))
    site,k,_=key
    log=load(next((root/k/'lookout').rglob(site+'_sr9_flat_clean/review.json')))
    waits=[e['ms'] for e in log['events'] if e.get('look')=='wait']
    require(waits,'missing guard')
    print('DONE',site,k,log['reason'],waits[0],waits[-1],log['restarts'],flush=True)
    return r

def inputs():
    return {p.name:sha(p) for p in [Path(__file__),Path(guard.__file__),HERE/'plan.md',Path(restart.__file__)]}

def launch(root,n,scope):
    cfg=config()
    tasks=[t for t in cfg['jobs'] if t[0] in world.FULL] if scope=='known' else [
       ['U801','avoid_'+k,'lookout'] for k in ('clear','right')]
    stamps=inputs()
    root.mkdir()
    write(root/'设计.json',dict(parent=PIN,config=cfg,tasks=tasks,inputs=stamps,device=False))
    for s,k,a in tasks:
        p=root/k/a/'mask/alert'
        if not p.exists():study.runs.e.previous.sim.tx.prepare(p,cfg['maps'])
    model=study.model()
    with ProcessPoolExecutor(n) as pool:
        js=[pool.submit(job,(root,cfg,model,t)) for t in tasks]
        for f in as_completed(js):f.result()
        write(root/'回执.json',[f.result() for f in js])
    require(stamps==inputs(),'source drift')

if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])

"""Rebuild each candidate from scratch under the stricter pre-departure interlock."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import tempfile,sys
from unittest.mock import patch
from . import missions,phase,order
from .missions import require,e,write,sha,HERE


def repeat(args):
    root,cfg,model,key,arm=args
    path=root/arm
    s,k,a=key
    with patch.object(missions.stage,'Gate',order.OrderedGate),patch.object(missions.runs.world,'MS',cfg['horizon']):
        rec=missions.job((path,model,cfg,*key))
    rel=Path(k)/a
    original=HERE/arm/rel
    g=s+'-gate.json'
    require(rec==e.receipts.read(original/(s+'-run.json')) and sha(path/rel/g)==sha(original/g),'mismatch')
    print('MATCH',arm,s,k,flush=True)
    return dict(kind=k,branch=arm,gate=sha(original/g),body=rec['pose'],**rec['record'])


def prove(dest,n):
    jobs=[]
    with tempfile.TemporaryDirectory(prefix='p30w-ordered-') as tmp:
        root=Path(tmp)
        for arm in ['watch',*phase.BAYS]:
            cfg,model=missions.design('watch') if arm=='watch' else phase.design(arm)
            require(cfg==e.receipts.read(HERE/arm/'设计.json'),'configuration')
            for key in cfg['jobs']:
                s,k,a=key
                target=root/arm/k/a/'mask/alert'
                if not target.exists():e.previous.sim.tx.prepare(target,cfg['maps'])
                jobs.append((root,cfg,model,key,arm))
        with ProcessPoolExecutor(n) as pool:
            futures=[pool.submit(repeat,j) for j in jobs]
            results=[f.result() for f in futures]
    write(dest,dict(files={p.name:sha(p) for p in (Path(order.__file__),Path(__file__))},runs=results))


if __name__=='__main__':prove(Path(sys.argv[1]),int(sys.argv[2]))

"""Full-run regression on all saturation maps and the complete slope/pulse group."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
from .ramp import hold_plant,Ramp,m,load,write,require,csv_out,sha,audit,match


def work(args):
    with patch.object(hold_plant,'Hold',Ramp):
        return m.trial(args)


def run(base,target):
    target.mkdir()
    data=[]
    for group,scenes in [('main',[x for x in m.scenes()+m.layouts() if x['id'] in ('P16','P23','P27','P29','P46')]),
                         ('stress',[x for x in m.unseen() if x['id']>='P39'])]:
        jobs=[(target/group,s,t,k,'clean' if group=='main' else 'pulse',900000)
          for s in scenes for t in (['flat'] if group=='main' else ['up2','down_band']) for k in ['sr9','fit1']]
        (target/group).mkdir()
        write(target/group/'design.json',dict(script=sha(Path(__file__)),jobs=[(s['id'],t,k) for _,s,t,k,_,_ in jobs]))
        with ProcessPoolExecutor(max_workers=10) as pool:results=list(pool.map(work,jobs))
        write(target/group/'results.json',results)
        for r in results:
            name=r['name']
            folder=group if group=='stress' or name.startswith('P46') else '扩展/main'
            match(base/folder/name,target/group/name)
            data.append(audit.score((target,group,r)))
    require(len(data)==26,'scope')
    for name,rows in [('逐次',[v[0] for v in data]),('恢复',[e for v in data for e in v[1]]),
                      ('回执',[e for v in data for e in v[2]])]:
        csv_out(target/(name+'.csv'),rows)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))

"""Recompute physics and all stop audits in temporary directories."""
from .source import *
from . import dynamics,earlier,policy,score,patrol,tapes
from s2r_rebound.recheck import same
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
import sys,json
def verify_stop(item):
    source,pair=item
    e,row=pair
    if e['case']=='clear':
        root=patrol.audit.folder_for(HERE/'巡检',e)
        for f in (patrol.BASE/'巡检/normal'/root.name).iterdir():require(sha(root/f.name)==sha(f),'changed receipt')
        return
    seed={k:source[k] for k in e}
    proof,_=patrol.checked(HERE/'巡检',(seed,row))
    require(all(str(v)==source[k] for k,v in proof.items() if v is not None),'stop')
def check(n):
    require(1<=n<=20,'workers')
    with TemporaryDirectory(dir=HERE) as d:
        p=Path(d)
        dynamics.run(p/'物理',n);same(HERE/'物理',p/'物理')
        earlier.run(p/'早场',n,p/'物理');same(HERE/'早场',p/'早场')
        policy.run(p/'指令');same(HERE/'指令',p/'指令')
        tapes.run(p/"同起点");same(HERE/"同起点",p/"同起点")
        score.run(p/'对照',p);same(HERE/'对照',p/'对照')
    table={(r['site'],r['case']):r for r in read(HERE/'巡检/制动.csv')}
    require(patrol.stamp()==json.loads((HERE/'巡检/方案.json').read_text()),'patrol')
    with ProcessPoolExecutor(n) as pool:
        list(pool.map(verify_stop,[(table.get((p[0]['site'],p[0]['case'])),p) for p in patrol.tasks()]))
    print('物理、早场、指令、对照逐字节复现，停车与完巡 204 单核对一致')
if __name__=='__main__':check(int(sys.argv[1]))

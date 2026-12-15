"""Independent offline fault exercise. The job graph triggers each new MuJoCo scene."""
from pathlib import Path
import json,os,subprocess,sys
from s2r_interleave.planner import candidates
from s2r_unified.dispatch import receipt
from .grade import score
from .source import HERE,require,save
from .mission import drive

def run(dest):
    orders=dict(V702='ahead',V720='stall',V703='ahead')
    allowed={x[0] for x in candidates()}
    require(set(orders)<=allowed,'site list')
    dest.mkdir()
    def record(item):
        with (dest/'events.jsonl').open('a') as out:
            print(json.dumps(item),file=out,flush=True)
            os.fsync(out.fileno())
        print(item,flush=True)
    def runner(site):
        tag=orders[site]
        root=dest/('实跑'+tag)
        subprocess.run(['bash',str(HERE/'run.sh'),tag,str(root),'1',site],stdin=subprocess.DEVNULL,check=True)
        r,c,v=score((root,tag,site,'pauseC'))
        save(dest/(site+'.csv'),[r])
        if v:save(dest/(site+'到站.csv'),v)
        if c:save(dest/(site+'横穿.csv'),[c])
        return dict(receipt(site,'pauseC',r,v,allowed),timing=tag,pending_capture=r['pending_capture'],
             within_slots=[x['station'] for x in v if x['within']],photos=[x['photo'] for x in v],
             return_mm=r['home_mm'],return_deg=r['home_deg'])
    report=drive(orders,runner,record)
    require(not report.get('error'),'unverified simulation')
    result=dict(report,orders=orders,simulation=True,device=False,authorized=False,transit=False,live_provider=False,
        fresh=True,model_calls='scripted',coordinator='LangGraph')
    with (dest/'receipt.json').open('x') as f:print(json.dumps(result,indent=2,ensure_ascii=False),file=f)

if __name__=='__main__':run(Path(sys.argv[1]))

"""Two-tour budget computed only from the sealed single-tour reference."""
from .run import require,sha,PARENT,HERE
from .queue import CONTROLS
from .audit import output,model
import csv,json,subprocess,sys
from pathlib import Path

def estimate(ms):
    if type(ms)!=int or ms<=0 or ms%200:raise ValueError('invalid completion tick')
    return 2*ms+3200

def plan():
    src=PARENT/'评估fresh/执行.csv'
    require(sha(src)=='8d30cd8e5053e2ded2f9afbc17a28f9b25b006599f0682532de5c2f44305a93f','unverified data')
    with src.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    out=[]
    for r in rows:
        site=r['site'];duration=estimate(int(r['end_ms']))
        candidate=duration<=890000 and r['complete']==r['qualified']=='1' and r['visits']=='3' and site not in CONTROLS
        out.append(dict(site=site,mode=r['mode'],route=r['route_sha'],control=int(site in CONTROLS),
            ms=int(r['end_ms']),forecast_ms=duration,eligible=int(candidate),budget_left=900000-duration))
    require(len(out)==32 and len({v['site'] for v in out})==len({v['route'] for v in out})==32,'layouts')
    return sorted(out,key=lambda row:(row['forecast_ms'],row['site']))

def start(dest):
    require(dest.is_absolute() and dest.resolve()==dest and not dest.exists() and not dest.is_symlink(),'fresh path only')
    dest.mkdir(mode=0o700)
    rows=plan()
    output(dest/'预算.csv',rows)
    choice=next((r for r in rows if r['eligible']),None)
    if not choice:raise SystemExit(3)
    site=choice['site']
    print(site,choice['forecast_ms'],flush=True)
    subprocess.run(['bash',str(HERE/'continuous.sh'),str(dest),'normal/'+site],check=True)
    result=model(dest/'normal'/site,HERE/'物理')
    require(result['route']==choice['route'] and result['mode']==choice['mode'],'unexpected dispatch target')
    with (dest/'调度.json').open('x') as f:
        json.dump(dict(simulation=True,online=False,device=False,request=choice,actual=result),f,ensure_ascii=False,indent=2)
    if result['complete']!=2:raise SystemExit(3)
if __name__=='__main__':start(Path(sys.argv[1]))

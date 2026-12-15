"""Offline evidence-only queue or a fresh MuJoCo run. No provider or device interface."""
from pathlib import Path
from unittest.mock import patch
import sys, json, subprocess, sqlite3
from contextlib import closing
from .review import TAGS,read,require,queue,dispatch,HERE,sha
from .score import trial

OPTIONS=(*TAGS,'pauseC','native')
def order(lines):
    result={}
    approved=dispatch.plan()[1]
    for line in lines:
        s,tag=line.split('=',1)
        require(s in approved and tag in OPTIONS and s not in result,'select unique eligible sites with known experiments')
        result[s]=tag
    require(result,'empty plan')
    return result

def validate(rerun,r):
    require({k:'' if v is None else str(v) for k,v in rerun.items()}==r,'fresh result disagrees')

def fresh_run(base,site,tag):
    moving=tag=='drive'
    k='pauseC' if moving else tag
    directory=base/'前进' if moving else base
    logs=directory/'日志'
    logs.mkdir(exist_ok=True,parents=True)
    file=logs/(site+'_'+k+'.log')
    with file.open('x') as f:
        result=subprocess.run([sys.executable,'-Bu','-m','s2r_gapstudy.'+('drive' if moving else 'trial'),
            str(directory/'试验'),site,k],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    with file.with_suffix('.log.rc').open('x') as f:print(result.returncode,file=f)
    result.check_returncode()
    r,=[x for x in read(HERE/'核验'/('前进.csv' if moving else '复核.csv')) if x['site']==site and x['profile']==tag]
    validate(trial((directory,site,k)),r)

def execute(mapping,new=None):
    valid=dispatch.plan()[1]
    require(type(mapping) is dict and mapping and all(s in valid and k in OPTIONS for s,k in mapping.items()),"invalid plan")
    def run(site):
        tag=mapping[site]
        if tag in TAGS:
            if new is not None:fresh_run(new,site,tag)
            q=queue(tag,[site])
        else:
            q=dispatch.submit(tag,[site],new)
        require('error' not in q and len(q['results'])==1,'unverifiable evidence')
        return dict(**q['results'][0],experiment=tag,assumed_rx20=tag!='native')
    with patch.object(dispatch,'PROFILES',(*dispatch.PROFILES,'sequence')):
        result=dispatch.evaluate('sequence',list(mapping),run)
    result.pop('rx20_hypothesis')
    return dict(result,fresh=new is not None,orders=mapping,shared_world=False)

def site(name):
    idx=HERE/'巡检.sqlite3'
    require(sha(idx)==json.loads((HERE/'回读.json').read_text())['sqlite_sha256'],'catalog')
    with closing(sqlite3.connect(idx.as_uri()+'?immutable=1&mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        m=db.execute('select * from gap_layouts where site=?',(name,)).fetchone()
        require(m is not None,'unknown site')
        r=db.execute('select profile,mode,fault_ms,zero_ms,quiet_ms,travel_mm,yaw_deg,full_path from gap_stop where site=?',(name,))
        return dict(environment=dict(m),simulation=[dict(a) for a in r],authorized=False,
            eligible_for_sequence=name in dispatch.plan()[1])

if __name__=='__main__':
    op,*args=sys.argv[1:]
    if op=='site':print(json.dumps(site(*args),indent=2,ensure_ascii=False))
    else:
        require(op in ('dispatch','sequence'),'offline only')
        new=Path(args.pop(0)).absolute() if op=='dispatch' else None
        commands=order(args)
        if new is not None:new.mkdir()
        out=execute(commands,new)
        print(json.dumps(out,indent=2,ensure_ascii=False))
        sys.exit(2 if 'error' in out else 0 if out['state']=='COMPLETED' else 3)

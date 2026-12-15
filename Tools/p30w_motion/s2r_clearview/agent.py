"""Single offline Agent mission, with exact replay and evidence-only readout options."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys
from . import experiment as ex
from .context import HERE
from s2r_crossing.metrics import assess
from s2r_crossing import ledger,grade
from . import matrix
from .experiment import require,sha,load

def select(cfg,site,side,name='medium',batch='standard'):
    key=(batch,name,site,'avoid_'+side,'lookout')
    if list(key) not in cfg:raise ValueError('unknown offline mission')
    return list(key)

def details(r,c):
    return dict(site=r['site'],case=r['kind'],sensor=r['name'],batch=r['batch'],
        mode=c['provider'],proposal='scripted',model='SR9',result=c['outcome'],
        reason=r['reason'],time_ms=int(r['end_ms']),stations=int(r['panels']),
        acknowledgements=int(r['signed']),steps=int(r['steps']),
        warning_ms=r['warning_ms'],entry_ms=r['entry_ms'],hold_ms=r['body_fixed_ms'],
        graph_lead_ms=r['upstream_fixed_ms'],strict500=r['strict500'],screen=int(r['passed']),
        dock_mm=round(float(r['home_mm']),2),dock_deg=round(float(r['heading_deg']),3),
        trace=r['trace'],deployment='REVIEW',device=False,authorized=False)

def single(site,side,name='medium',batch='standard'):
    cfg,roster=matrix.cases()
    key=select(roster,site,side,name,batch)
    d=cfg[batch]
    design=load(HERE/'三维/设计.json')
    require(design['inputs']==ex.pins() and d==design['cases'][batch] and design['extra']==matrix.stamps(),'changed inputs')
    record=grade.marker(HERE/'三维',key)
    require(record,'no archived record')
    old=assess(HERE/'三维',d,record)
    before,old_evidence=ledger.receipt(HERE,old)
    with TemporaryDirectory(prefix='p30w-offline-') as scratch:
        root=Path(scratch)/'三维'
        p=ex.old.folder(root,key)/key[3]/key[4]/'mask/alert'
        ex.study.runs.e.previous.sim.tx.prepare(p,d['cfg']['maps'])
        token=ex.run((root,ex.study.model(),d,key))
        r=assess(root,d,token)
        c,panels=ledger.receipt(root.parent,r)
        require(token==record and r==old and c==before and panels==old_evidence,'trajectory changed')
        return dict(**details(r,c),reproduced=True)

def inspect(site):
    # No motion API is present. Never infer deployment permission from a nominal mission.
    summary=load(HERE/'核验/核验.json')
    require(summary['inputs']==ex.pins() and all(sha(HERE/'核验'/k)==v for k,v in summary['hashes'].items()),'scores')
    matches=[r for r in grade.read(HERE/'核验/地图.csv') if r['site']==site]
    if len(matches)!=1:raise ValueError('not a U map')
    row=matches[0]
    runs=[r for r in grade.read(HERE/'核验/任务.csv') if r['site']==site and r['batch']=='standard' and r['name']=='medium']
    require(len(runs)==3 and row['status']=='REVIEW' and row['device']=='0','missing nominal runs')
    return dict(site=site,standard_runs=[details(r,ledger.receipt(HERE,r)[0]) for r in runs],
          tested=int(row['tested']),screened=int(row['passed']),deployment='REVIEW',reason=row['reason'],
          device=False,authorized=False)

def main(argv):
    try:
        mode,*args=argv
        if mode=='inspect':data=inspect(*args)
        elif mode=='run':data=single(*args)
        else:raise ValueError('mode')
    except Exception as exc:
        print(json.dumps(dict(error=type(exc).__name__,device=False,authorized=False,deployment='REVIEW')))
        raise SystemExit(3) from exc
    print(json.dumps(data,ensure_ascii=False))
if __name__=='__main__':main(sys.argv[1:])

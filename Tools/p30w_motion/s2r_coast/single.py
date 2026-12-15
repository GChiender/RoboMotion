"""Re-integrate one diagnostic in a private temporary directory, never dispatch to a device."""
from pathlib import Path
import argparse,json,sys,tempfile
from . import study,novel,anticipate,provenance
from .decision import TRAIN,SITES,check,BASE
from .proof import OLD,HERE,read,load,sha,require
from .audit import earlier

MODES=('straight','pulse','predict')
CASES=('clear','right','left','plusslow','minusslow','plusfast','minusfast')

def plan(site,mode,case):
    if mode not in MODES or case not in CASES:raise ValueError('invalid experiment')
    kind='avoid_'+case
    if site in SITES and case=='clear':
        cfg=anticipate.configure('new') if mode=='predict' else novel.configure(mode)
        rows=[r for r in read(HERE/'汇总/积分.csv') if r['strategy']==mode and r['site']==site]
    elif site in TRAIN and mode=='pulse':
        cfg=study.schedule('buffer')
        cfg['jobs']=load(OLD/'宽带/设计.json')['jobs']
        rows=[r for r in read(HERE/'汇总/全组.csv') if r['site']==site and r['plan']=='buffer' and r['kind']==kind]
    else:raise ValueError('unregistered simulation')
    jobs=[[site,'avoid_clear','lookout']]
    if case!='clear':jobs.append([site,kind,'lookout'])
    require(len(rows)==1 and all(j in cfg['jobs'] for j in jobs) and rows[0]['device']=='0','case mismatch')
    return cfg,jobs,rows[0]


def run(site,mode,case):
    require(provenance.snapshot(HERE)==load(HERE/'来源.json'),'design changed')
    cfg,jobs,ref=plan(site,mode,case)
    decision=check(site)
    expected=(HERE if site in SITES else BASE)/ref['source']
    require(sha(expected)==ref['trace'],'source')
    model=study.model()
    job={'straight':study.prior.job,'pulse':study.timed,'predict':anticipate.job}[mode]
    with tempfile.TemporaryDirectory(prefix='offline-single-') as tmp:
        root=Path(tmp)/('buffer' if site in TRAIN else 'new' if mode=='predict' else mode)
        root.mkdir()
        for key in jobs:
            folder=root/key[1]/key[2]
            study.runs.e.previous.sim.tx.prepare(folder/'mask/alert',cfg['maps'])
            receipt=job((root,model,cfg,*key))
        require(receipt==load(folder/(site+'-run.json')),'receipt mismatch')
        row,=earlier.score((root,cfg,model,key,receipt))[0]
        for field in ('site','trace','reason','kind','chosen','strict','signed'):
            require(str(row[field])==ref[field],'different '+field)
        return dict(site=site,controller=mode,case=case,simulation_only=True,device=False,
            mission_result=row['reason'],signed=int(row['signed']),returned=bool(row['strict']),
            passed=bool(row['chosen']),route_review=decision[0],overlap_ms=float(row['overlap_ms']),
            trace=row['trace'],evidence=str(expected))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site')
    parser.add_argument('mode',nargs='?',default='pulse',choices=MODES)
    parser.add_argument('case',nargs='?',default='clear',choices=CASES)
    try:
        result=run(**vars(parser.parse_args()))
    except ValueError as ex:
        parser.error(str(ex))
    print(json.dumps(result,ensure_ascii=False))
    sys.exit(0 if result['passed'] else 3)

"""Virtual diagnostics only. Trace digests and actual receipts, never operational control."""
from pathlib import Path
import json,math,sys,tempfile,gzip
from . import study,results,clocks,split,link,grade
from .study import sha,load,read,require,HERE,OLD,world
PIN='325cb42b4935a27106971d593b523464c9705984f523d2fccab47582cd0214c9'
ROOT=OLD.parent/'盲区前停01'

def frozen():
    require(ROOT.resolve()==ROOT and sha(ROOT/'SHA256SUMS')==PIN,'seal')
    keys={n:h for h,n in (line.split('  ',1) for line in (ROOT/'SHA256SUMS').read_text().splitlines())}
    def verify(rel):
        f=ROOT/rel
        require(f.resolve()==f and f.is_relative_to(ROOT) and keys[rel]==sha(f),'source')
        return f
    return verify

def dispatch(s,pose):
    def status(reason,n=0,k=0):
        return dict(site=s,status='REVIEW',reason=reason,verified=n,passed=k,started=False,authorized=False,device=False)
    if s not in world.FULL:return status('UNREGISTERED')
    if len(pose)!=3 or not all(type(z) in (int,float) and math.isfinite(z) for z in pose):return status('INVALID')
    if math.hypot(pose[0]-1.8,pose[1]-5.6)>.08 or abs(math.remainder(pose[2],360))>5:return status('POSE')
    try:
        verify=frozen()
        rows=[r for r in read(verify('汇总/总表.csv')) if r['site']==s and r['branch_id'] in ('split','held_wait')]
        d,=[r for r in read(verify('汇总/调度.csv')) if r['site']==s]
        for r in rows:require(sha(verify(r['source']))==r['trace'],'trajectory')
        require(results.decision(rows)==d['decision'] and d['device']=='0' and int(d['runs'])==len(rows)
          and sum(int(r['chosen']) for r in rows)==int(d['passed']),'decision')
        return status(d['decision'],len(rows),int(d['passed']))
    except (ValueError,OSError,KeyError,AssertionError,RuntimeError):return status('EVIDENCE')

def patrol(site,case):
    require(site in world.SITES and case in link.CASES,'case')
    cfg=link.design()
    r,=[r for r in read(HERE.parent/'link/正式/明细.csv') if r['site']==site and r['case']==case]
    with tempfile.TemporaryDirectory() as d:
        data=link.run((Path(d),cfg['maps'][site],cfg['routes'][site],case))
        require(data['raw_sha256']==r['raw_sha256'] and r['device']==r['authorized']=='0','ledger')
    return dict(model='SE2',device=False,authorized=False,site=site,case=case,status=r['status'],reason=r['reason'],
        panels=int(r['panels']),trigger_ms=r['trigger_ms'],stop_ms=r['stop_ms'],trace=data['raw_sha256'])

def one(site,case,at='original'):
    kind='avoid_'+case
    require(site in world.FULL,'unregistered')
    if at=='original':
        cfg,tasks=split.scheduled()
        root='分段';arm='split';ms=14000
        label='original'
    else:
        label=at+'-wait'
        spec=clocks.matrix()[label]
        cfg,tasks=spec['cfg'],spec['tasks']
        root='异时/'+label;arm='wait';ms=spec['horizon']
    jobs=[k for k in tasks if k[0]==site and k[1] in ('avoid_clear',kind)]
    require([site,kind,'lookout'] in jobs,'missing test')
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d)/root
        folder.mkdir(parents=True)
        model=study.study.model()
        for j in jobs:
            p=folder/j[1]/'lookout/mask/alert'
            study.study.runs.e.previous.sim.tx.prepare(p,cfg['maps'])
            if at=='original':rec=study.job((folder,cfg,model,j))
            else:rec=clocks.run((folder,spec,model,j))
            groups=grade.one((folder,cfg,model,j,rec,arm,ms,label))
            row,=groups[0]
            reference,=[r for r in read(HERE/'汇总/总表.csv') if (site,j[1],arm,label)==(r['site'],r['kind'],r['strategy'],r['batch'])]
            require(all(str(row[k])==reference[k] for k in ('trace','chosen','reason','strict_both','signed','end_ms')) and
                   sha(HERE/reference['source'])==row['trace'],'unexpected replay')
        return dict(model='SR9',site=site,case=case,clock=at,device=False,authorized=False,status='REVIEW',
            reason=row['reason'],motion_pass=bool(row['chosen']),intent_pass=bool(row['strict_both']),
            clean_pre500=bool(int(reference['all_layers_500'])),entry_ms=row['entry_ms'],intent_ms=row['upstream_ms'],
            execution_ms=row['overlap_ms'],signed=int(row['signed']),trace=row['trace'])

if __name__=='__main__':
    mode,*args=sys.argv[1:]
    if mode=='dispatch':
        try:pose=list(map(float,args[1:]))
        except ValueError:pose=[]
        answer=dispatch(args[0] if args else '',pose)
    elif mode=='one':answer=one(*args)
    elif mode=='patrol':answer=patrol(*args)
    else:raise SystemExit('unexpected mode')
    print(json.dumps(answer,ensure_ascii=False))
    sys.exit(0 if answer['status']=='COMPLETED' else 3)

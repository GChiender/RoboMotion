"""Build the recoverable relative inventory and separately check the sealed trial archive."""
import math,sys,csv
from pathlib import Path
from collections import Counter
from importlib.metadata import version
import numpy as np
from .hold_review import csv_rows,issues,dependencies,PLAN,ROOT,read,write,sha,require,export


def combined(root):
    trials=[];receipts=[]
    for sub,table,feedback in [('', '逐圈.csv','逐回执.csv'),('beacon','锚点对照.csv','回执.csv'),
                               ('guard','逐圈.csv','逐回执.csv')]:
        trials+=csv_rows(root/sub/table)
        receipts+=csv_rows(root/sub/feedback)
    require(len(trials)==216 and len({r['trace'] for r in trials})==216,'all scenarios required')
    return trials,receipts


def review(root,rows,replies):
    bytrace={}
    for f in replies:bytrace.setdefault(f['trace'],[]).append(f)
    for r in rows:
        path=root/r['trace'];doc=read(path.with_suffix('.json'))
        require(sha(path)==r['npz_sha'] and sha(path.with_suffix('.json'))==r['json_sha'],'trial digest')
        f=bytrace.get(r['trace'],[])
        require(len(f)==len(doc['feedback'])==int(r['feedback']),'receipt count')
        with np.load(path) as data:
            p=data['plant'];frames=data['packet'][159:];controls=data['requested']
            require(len(p)==int(r['steps']) and len(frames)==len(p)+1,'n')
            first_bad=next((j for j,v in enumerate(frames[:,16]) if v),None)
            if first_bad is not None:require(not controls[first_bad:].any(),'stale sensor motion')
            for actual,record in zip(doc['feedback'],f,strict=True):
                require(actual['ms']==int(record['ms']) and int(actual['accepted'])==int(record['accepted']),'ledger')
                j=actual['ms']//20;_,target,heading,_=doc['tasks'][actual['index']]
                q=p[j-1];w,x,y,z=q[3:7]
                angle=math.atan2(2*(z*w+x*y),w*w+x*x-y*y-z*z)
                ok=bool(math.dist(target,q[:2])<=.08 and abs(math.remainder(angle-heading,2*math.pi))<=math.radians(5)
                        and np.linalg.norm(p[j-25:j,7:9],axis=1).max()<=.01 and abs(p[j-25:j,12]).max()<=.05)
                if actual['injected']:
                    require(not actual['accepted'],'spoofed acknowledgment')
                    verdict='protocol_refused'
                else:
                    verdict={ (False,True):'false_accept',(False,False):'correct_reject',
                              (True,False):'false_reject',(True,True):'valid'}[(ok,actual['accepted'])]
                require(verdict==record['verdict'],'receipt audit')
        require(sum(int(q['accepted']) for q in f)==int(r['accepted']),'accepted count')
    totals=issues(replies)
    require(sum(int(v['false_accept']) for v in rows)==totals['false_accepted'],'bad positive count')
    require(sum(int(v['false_reject']) for v in rows)==totals['false_rejected'],'bad negative count')
    return totals


def index(root):
    rows,replies=combined(root)
    totals=review(root,rows,replies)
    clauses=('steps','events','actions','accepted','feedback','strict','renewed','uninterrupted',
             'unsafe_start','false_accept','false_reject','collision','path_limit','clipped_steps')
    combined_summary=dict(n=len(rows),**{k:sum(int(r[k]) for r in rows) for k in clauses},
            receipts=totals,program=sha(Path(__file__)),
            groups=dict(Counter(r['group'] for r in rows)),
            peaks={k:max(float(v[k]) for v in rows) for k in ['max_load_N','brake_peak_Nm',
                   'all_wheel_peak_Nm','peak_tilt_deg','max_dev_mm']})
    fields=list(dict.fromkeys(k for v in rows for k in v))
    export(root/'全批试次.csv',[{k:v.get(k,'') for k in fields} for v in rows])
    write(root/'全批汇总.json',combined_summary)
    inputs=dependencies(root.parent,[*PLAN.parent.glob('*.py'),*PLAN.parent.glob('*.md'),
            *Path(__file__).parent.glob('hold*.py')])
    prior=read(root/'恢复清单.json')
    for k in ('worktree','full'):
        for name,h in prior[k].items():
            if name in inputs[k]:require(inputs[k][name]==h,'drifted input')
            inputs[k][name]=h
    inputs['software'].update({p:version(p) for p in ['langgraph','pydantic','langsmith']})
    write(root/'总恢复清单.json',inputs)
    print(combined_summary,flush=True)


def check(root):
    manifest=(root/'SHA256SUMS').read_text().splitlines()
    require(len(manifest)==len([p for p in root.rglob('*') if p.is_file()])-1,'missing outputs')
    for item in manifest:
        h,p=item.split('  ',1)
        require(not Path(p).is_absolute() and '..' not in Path(p).parts and sha(root/p)==h,'package changed')
    meta=read(root/'总恢复清单.json')
    for key,base in [('worktree',ROOT),('full',Path.home()/'Workspace/RoboDog')]:
        for path,h in meta[key].items():
            require(not Path(path).is_absolute() and '..' not in Path(path).parts and sha(base/path)==h,'dependency '+path)
    rows,f=combined(root)
    require(review(root,rows,f)==read(root/'全批汇总.json')['receipts'],'denominator mismatch')
    print('OK files',len(manifest),'sources',len(meta['worktree']),len(meta['full']),'trials',len(rows),
        'feedback',len(f),'sha256',sha(root/'SHA256SUMS'))


if __name__=='__main__':{'index':index,'check':check}[sys.argv[1]](Path(sys.argv[2]))

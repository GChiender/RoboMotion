"""Duplicate checks on all observations, hold signals, poses, and signed receipts."""
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from s2r_sweep import audit as earlier
from s2r_passage import pipeline
from . import study,novel,proof
from .proof import HERE,OLD,PLANS,read,load,sha,require,save


def replay(root,out,n):
    plan=root.name
    cfg=study.schedule(plan) if plan in PLANS else novel.configure(plan)
    model=study.model()
    def store(folder,name,rows):
        if name=='入区' and plan!='buffer':
            require(not rows,'unexpected encounter')
            return
        save(folder,name,rows)
    with patch.object(pipeline,'one',earlier.score),patch.object(pipeline.study,'design',lambda:(cfg,model)),patch.object(pipeline,'save',store):
        pipeline.collect(root,out,n)


def prefix(f0,f1,start):
    if start<0:
        require(sha(f0)==sha(f1),'different nontriggered trace')
        return
    with np.load(f0) as a,np.load(f1) as b:
        require(start<min(len(a['mit']),len(b['mit'])),'outside trajectory')
        np.testing.assert_array_equal(a['warm'],b['warm'])
        for name in ('plant','mit','torques','command','requested','observations'):
            u=a[name];v=b[name]
            limit=start+int(name in ('command','requested','observations'))
            np.testing.assert_array_equal(u[:limit],v[:limit],err_msg=name)
        base=a['mit'][start].copy()
        new=b['mit'][start].copy()
        require(not b['command'][start].any() and not np.array_equal(new,base),'first pulse')
        new[-4:,2]=base[-4:,2]
        np.testing.assert_array_equal(new,base)


def compare(item):
    folder,row,other,archive,spec=item
    arm=folder.name
    s,k=row['site'],row['kind']
    root=folder.parent/row['source']
    require(root.is_relative_to(folder) and sha(root)==row['trace'],'candidate trace')
    p=folder/k/row['arm']
    r=load(p/(s+'-run.json'))
    require(r['record']['trace']==row['trace'] and sha(p/(s+'-body.npz'))==row['pose'] and
          sha(p/(s+'-gate.json'))==row['gate_sha'],'manifest')
    summary,events=proof.check(root,arm!='straight')
    if arm!='straight':
        before=archive/other['source']
        require(sha(before)==other['trace']==spec['trace'],'baseline trace')
        require(summary['first']==int(spec['first']) and summary['trigger']==int(spec['trigger']),'trigger match')
        prefix(before,root,int(spec['first']))
    if row['reason']!='complete':require(int(row['post_review_nonzero'])==0,'unsafe response')
    uid=dict(batch=arm,site=s,kind=k,trace=row['trace'])
    return dict(**uid,**summary),[dict(**uid,**e) for e in events]


def applied(row):
    """Distinguish hypothetical clock edges from differences in recorded MIT."""
    baseline=row['batch']=='straight'
    result=dict(row)
    for key in ('first','trigger','step','triggers'):
        default=0 if key=='triggers' else -1
        result['possible_'+key]=row[key] if baseline else default
        if baseline:result[key]=default
    return result


def process(base,audit,out,n):
    out.mkdir()
    old={(r['plan'],r['site'],r['kind']):r for plan in PLANS.values() for r in read(OLD/(plan+'核验')/'任务.csv')}
    clip={(r['plan'],r['site'],r['kind']):r for r in read(HERE/'筛查/筛查.csv')}
    summary=[];events=[]
    for arm in (*PLANS,'straight','pulse'):
        folder=base/('回放' if arm in PLANS else '新图')/arm
        table=read(audit/arm/'任务.csv')
        jobs=[]
        for r in table:
            key=arm,r['site'],r['kind']
            if arm in PLANS:ref,archive,spec=old[key],OLD,clip[key]
            elif arm=='pulse':ref,archive,spec=nominal[r['site']],base/'新图',timing[r['site']]
            else:ref=archive=spec=None
            jobs.append((folder,r,ref,archive,spec))
        with ProcessPoolExecutor(n) as pool:records,extra=zip(*pool.map(compare,jobs))
        summary.extend(records);events.extend(sum(extra,[]))
        if arm=='straight':
            nominal={r['site']:r for r in table}
            timing={r['site']:r for r in records}
        print(arm,len(records),sum(r['triggers'] for r in records),flush=True)
    require(len(summary)==112 and not any(e['blocked'] for e in events),'scope or alarm')
    save(out,'逐项',[applied(r) for r in summary])
    save(out,'补偿',[e for e in events if e['batch']!='straight'])
    save(out,'基线假设',[{('possible_'+k if k not in ('batch','site','kind','trace') else k):v
                   for k,v in e.items()} for e in events if e['batch']=='straight'])


if __name__=='__main__':
    if sys.argv[1]=='pairs':process(*map(Path,sys.argv[2:5]),int(sys.argv[5]))
    else:replay(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))

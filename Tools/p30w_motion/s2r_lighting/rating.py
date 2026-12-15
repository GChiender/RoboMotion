"""Audit the delayed camera inputs, held commands, exact solver output, and route attribution."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_scenecam import edge_run, rating as previous
from s2r_earlystop.grade import csv_out,read
from . import run,path,scene
from .context import HERE,write,load
from .run import sha,require,PRIOR,GROUPS

def matched(a,b):
    na,nb=len(a['command']),len(b['command'])
    n=min(na,nb)
    key='length' if na!=nb else None
    for field in ('requested','command','mit','plant'):
        x=a[field];y=b[field]
        if (len(x)!=na or len(y)!=nb or x.shape[1:]!=y.shape[1:] or
            not np.isfinite(x).all() or not np.isfinite(y).all()):raise ValueError(field)
        if not n:continue
        hits=np.flatnonzero((x[:n]!=y[:n]).reshape(n,-1).any(axis=1))
        if hits.size:n=int(hits[0]);key=field
    return dict(count=n,difference=key)

def clearance(u,k):
    """Min. world x-coordinate of the rear lens along the final two segments."""
    q=u[k:,:7]
    a,b,c,d=q[:,3:].T
    # Rear points along -body-x. Lens is +0.12 along body-z.
    return float((q[:,0]-.44*(1-2*(c*c+d*d))+.24*(b*d+a*c)).min())

def compare(r,p,ref,changed):
    doc=load(p.with_name('review.json'))
    before=load(ref.with_name('review.json'))
    n=len(doc['tasks'])
    require(n==len(before['tasks'])==r['steps'],'different leg count')
    tasks=doc['tasks']
    if changed:
        require(before['tasks'][:-2]==tasks[:-2] and before['tasks'][-1]==tasks[-1] and
                before['tasks'][-2][1]==[.8,5.6] and tasks[-2][1]==[1.2,5.6],'route')
    else:require(before['tasks']==tasks,'changed itinerary')
    with np.load(p) as z,np.load(ref) as b:
        x=matched(z,b)
        oo=z['observations'];op=b['observations']
        entry=previous.first(oo[:,1]==n-2);prior=previous.first(op[:,1]==n-2)
        if changed:
            require(entry==prior and (x['count']>=entry if entry is not None else x['difference'] is None),'pre-turn drift')
        off=clearance(z['plant'],entry) if entry is not None else None
        off_prev=clearance(b['plant'],prior) if prior is not None else None
    r.update(changed=int(changed),reference=sha(ref),prefix_ms=x['count']*20,split=x['difference'],
             switch_ms=None if entry is None else entry*20,rear_lens_m=off,reference_lens_m=off_prev)

def score(args):
    root,spec,item,ref=args
    g=root.name;s=item['episode'][1]
    changed='return_change' in spec
    # Patch the renderer consumed by the post-run verifier only, never the classifier.
    with patch.object(previous,'scene',scene):
        r,votes=previous.score((root,spec,item))
    p=root.parent/r['source']
    with patch.object(edge_run,'MAIN',root.parent):
        events,detail=edge_run.read((g,item))
    require(events['trace_sha']==r['trace'] and events['invalid']==r['unknown'],'frame trace')
    r.update(extra=events['linked'],wait_ms=events['linked_ms'],terminal=int(events['terminal'] is not None),
             terminal_start_ms=events['terminal'])
    compare(r,p,ref/r['source'],changed)
    return r,votes,detail

def evaluate(root,out,n):
    g=root.name
    changed=root.parent.name=='改线'
    program=path if changed else run
    ref=root.parent.parent if changed else PRIOR
    spec=program.plan(g)
    receipt=load(root/'回执.json')
    require(spec==load(root/'设计.json') and spec['jobs']==[v['episode'] for v in receipt],'ledger')
    require(len(receipt)==32 and len({v['episode'][1] for v in receipt})==32,'missing site')
    require((root.parent/'空场/回执.json').is_file(),'paired clear source')
    scene.compile_rays()
    with ProcessPoolExecutor(n) as pool:
        res=list(pool.map(score,[(root,spec,r,ref) for r in receipt]))
    rows=[v for v,_,_ in res]
    votes=[v for _,batch,_ in res for v in batch]
    invalid=[v for _,_,batch in res for v in batch]
    out.mkdir(exist_ok=True)
    tables={g:rows,g+'签收':votes}
    if invalid:tables[g+'无效']=invalid
    hashes={}
    for key,items in tables.items():
        output=out/(key+'.csv')
        csv_out(output,items)
        hashes[output.name]=sha(output)
    write(out/(g+'.json'),dict(group=g,changed=changed,files=hashes,missions=len(rows),device=False,
        receipt=sha(root/'回执.json'),design=sha(root/'设计.json'),frames=sum(r['frames'] for r in rows)))
    print('MATCH',g,len(rows),len(votes),len(invalid),sum(r['qualified'] for r in rows),flush=True)

if __name__=='__main__':
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))

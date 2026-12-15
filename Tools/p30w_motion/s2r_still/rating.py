"""Reconstruct every altered actuator target and preserve the original acceptance rules."""
import sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_earlystop.grade import read,csv_out
from s2r_earlystop import coast_data
from s2r_scenecam import edge_run,rating as grade
from s2r_lighting import agent as history,scene
from s2r_lighting.rating import matched
from . import measures,brake,pose,experiment
from .experiment import OLD,sha,load,require
from .context import write
ORIGINAL=coast_data.reconstruct

def reconstruct(mode,stage,cmd,ob,stats,raw,gz,zero,cap,standard):
    base,chosen=ORIGINAL(raw,gz,zero,cap,standard)
    require(standard=='split','old schedule')
    if mode in ('pose','combined'):
        leg,cl=pose.reconstruct(raw,gz,zero,cap,cmd,None)
        require(cl==chosen,'changed selection')
        stop=(ob[:,18]==1)|(ob[:,19]!=1)
        leg[stop]=raw[stop]
    else:leg=base
    holds=measures.holds(ob)
    require(np.array_equal(stage['gate'][160:],holds),'wrong gate')
    expected=brake.reconstruct(holds,cmd,leg)
    if mode not in ('brake','combined'):
        require(not np.any(holds) or mode=='base','missing rear branch')
        expected=leg
    for key,estimate in [('leg',leg),('target',expected)]:
        np.testing.assert_allclose(stage[key][160:],estimate,atol=1e-12,rtol=0)
    angular=np.max(abs(leg-base),axis=1)
    trim=np.max(abs(expected-leg),axis=1)
    require(not (angular[~zero]>1e-12).any() and not (trim[~(holds&zero)]>1e-12).any(),'moving edit')
    edits=(trim>1e-12)|(angular>1e-12)
    stats.update(hip_ticks=int((angular>1e-12).sum()),filter_ticks=int((trim>1e-12).sum()),
        hip_rad=float(angular.max()),filter_rad=float(trim.max()),first_change_ms=grade.first(edits)*20 if edits.any() else None)
    return expected,chosen

def review(job):
    root,spec,item,old=job
    g=root.name
    b,site,k=item['episode'][:3]
    sd=root/b/'medium'/k/'lookout'/(site+'-stand.npz')
    require(sha(sd)==item['stand'],'invalid stand stage')
    digest=spec['standstill']
    target=root.parent/old['source']
    source=OLD/old['source']
    require(sha(source)==old['trace'],'changed parent')
    doc=load(target.with_name('review.json'))
    require(doc['tasks']==load(source.with_name('review.json'))['tasks'],'different itinerary')
    stats={}
    with np.load(sd) as stages,np.load(target) as data,np.load(source) as prior:
        cmd=data['command'];ob=data['observations']
        match=matched(data,prior)
        require(np.isfinite(ob).all() and np.array_equal(stages['target'][160:],data['mit'][:,:12,0]),'MIT')
        def predict(*args):return reconstruct(digest['profile'],stages,cmd,ob,stats,*args)
        with patch.object(grade,'scene',scene),patch.object(coast_data,'reconstruct',predict):
            row,votes=grade.score((root,spec,item))
        require(row['source']==old['source'] and row['site']==site and 'hip_ticks' in stats,'trace')
        if stats['first_change_ms'] is None:
            require(match['difference'] is None and row['trace']==old['trace'],'unexplained deviation')
        else:
            require(match['difference']=='mit' and match['count']*20==stats['first_change_ms'],'causality')
            j=match['count']
            require(np.array_equal(data['mit'][j,12:],prior['mit'][j,12:]) and np.array_equal(
                data['mit'][j,:12,1:],prior['mit'][j,:12,1:]),'unexpected first change')
    with patch.object(edge_run,'MAIN',root.parent):
        events,invalid=edge_run.read((g,item))
    require(events['trace_sha']==row['trace'] and events['invalid']==row['unknown'],'bad pixels')
    row.update(**stats,stand=item['stand'],reference=old['trace'],prefix_ms=match['count']*20,
        old_pass=int(old['qualified']),old_reason=old['reason'],old_complete=int(old['complete']),
        prior_ms=int(old['end_ms']),extra=events['linked'],wait_ms=events['linked_ms'],
        terminal=int(events['terminal'] is not None))
    print(g,site,row['reason'],row['old_pass'],row['qualified'],row['hip_ticks'],row['filter_ticks'],flush=True)
    return row,votes,invalid

def profile(group):
    return 'combined' if group=='后向' else 'pose'

def grade_all(root,out,n):
    g=root.name
    spec=experiment.plan(g,profile(g))
    receipt=load(root/'回执.json')
    require(spec==load(root/'设计.json') and spec['jobs']==[r['episode'] for r in receipt],'ledger')
    old=history.read('改线'+g)
    require(len(old)==len(receipt)==32,'incomplete')
    scene.compile_rays()
    jobs=[(root,spec,r,v) for r,v in zip(receipt,old,strict=True)]
    with ProcessPoolExecutor(n) as pool:result=list(pool.map(review,jobs))
    rows=[r for r,_,_ in result]
    votes=[r for _,ls,_ in result for r in ls]
    invalid=[r for _,_,ls in result for r in ls]
    out.mkdir(exist_ok=True)
    tables={g:rows,g+'签收':votes}
    if invalid:tables[g+'无效']=invalid
    hashes={}
    for key,items in tables.items():
        path=out/(key+'.csv')
        csv_out(path,items)
        hashes[path.name]=sha(path)
    write(out/(g+'.json'),dict(group=g,files=hashes,device=False,missions=len(rows),
        receipt=sha(root/'回执.json'),design=sha(root/'设计.json'),frames=sum(r['frames'] for r in rows)))
    print('MATCH',g,len(rows),len(votes),len(invalid),sum(r['qualified'] for r in rows),flush=True)

if __name__=='__main__':grade_all(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))

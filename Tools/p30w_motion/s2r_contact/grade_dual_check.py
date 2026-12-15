"""Regrade both hypotheses, include old controls as references, and inspect endpoint transients."""
from pathlib import Path
import sys
import numpy as np
from .grade_dual import stats,pick,GRID,ARCHIVE,TRANSFER,PLAN,ROOT,gc,g,t,read,write,require,sha
from .grade_transfer_check import verify,matched,summary
from .grade_proof import dependencies
from s2r_recheck.grade_check import export


def motion(q,c,j):
    require(0<j<len(q)-1,'invalid central difference')
    body=q[j,7:9]*1000
    centers=(c[j+1,:,:2].mean(0)-c[j-1,:,:2].mean(0))*25000
    return dict(base_mm_s=np.linalg.norm(body),wheels_mm_s=np.linalg.norm(centers),
        relative_mm_s=np.linalg.norm(body-centers),vx_mm_s=body[0],vy_mm_s=body[1],
        wx_mm_s=centers[0],wy_mm_s=centers[1],leg_max_rad_s=abs(q[j,29:41]).max(),
        rim_max_mm_s=108*abs(q[j,41:45]).max())


def details(src,row):
    path=src/row['trace']
    with np.load(path) as z,np.load(path.with_suffix('.contact.npz')) as kin:
        q,c,load=z['plant'],kin['centers'][160:],kin['load'][160:]
        times=[('P39_step5',read(path.with_suffix('.json'))['feedback'][4]['ms'])] if (
            row['layout']=='P39' and row['terrain']=='up2' and row['model_name']=='fit1') else []
        if row['review_ms'] is not None:
            times.append(('first_review',row['review_ms']))
        rows=[]
        for what,at in times:
            for j in range(max(1,at//20-21),min(len(q)-1,at//20+21)):
                rows.append(dict(model_name=row['model_name'],layout=row['layout'],terrain=row['terrain'],kd=row['kd'],
                    event=what,at_ms=at,ms=(j+1)*20,**motion(q,c,j),load_low=load[j].min(),
                    load_high=load[j].max(),trace=row['trace']))
        return rows


def run(src,root,fit):
    require(root.parent==src,'use sibling folder')
    base,other=src/'制动辨识01',src/'制动外推01'
    g.manifest(base,ARCHIVE)
    g.manifest(other,TRANSFER)
    require(sha(fit)==t.SOURCE,'wheel fit')
    frozen=read(root/'frozen.json')
    check=read(root/'check.json')
    require(check['frozen']==sha(root/'frozen.json') and frozen['plan']==sha(root/'plan.json'),'changed choice')
    for path,digest in read(root/'plan.json')['scripts'].items():
        require(sha(ROOT/path)==digest,'modified code')
    fixed=read(base/'plan.json')['fixed']
    layouts={s['id']:s for s in gc.unseen()}
    train=[];test=[];responses=[];contact=[];timeline=[]
    def evaluate(folder,jobs,name,stage,subset):
        for entry in jobs:
            sid=entry['id']
            require(entry['mark']==fixed[entry['terrain']+'_'+sid],'different exposure')
            r,b,c,d=verify(folder,entry,layouts[sid],name=='fit1')
            r['trace']=(folder/r['trace']).relative_to(src).as_posix()
            r['model_name']=name
            r['split']=stage
            for v in b+c+d:v.update(model_name=name,split=stage,trace=r['trace'])
            responses.extend(b);contact.extend(c);timeline.extend(d)
            subset.append(r)
            print(name,stage,r['case'],sid,r['strict'],r['reason'],r['review_ms'],flush=True)
    evaluate(base/'fit',frozen['original'],'sr9','prior_train',train)
    evaluate(root/'fit1_train',frozen['fit1'],'fit1','train',train)
    require(stats(train)==frozen['stats'] and pick(stats(train))==frozen['selected'],'inconsistent fit')
    selected=frozen['selected']
    old=read(base/'check.json')['trials']
    evaluate(base/'check',old,'sr9','prior_check',test)
    evaluate(other,read(other/'runs.json'),'fit1','prior_check',test)
    evaluate(root/'sr9_check',check['sr9'],'sr9','check',test)
    evaluate(root/'fit1_check',check['fit1'],'fit1','check',test)
    def keys(rows):return {(r['model_name'],r['layout'],r['terrain'],r['kd']) for r in rows}
    def expected(scenes,gains):
        return {(m,s,k,a) for m in ('sr9','fit1') for s in scenes for k in gc.TERRAINS for a in gains}
    require(keys(train)==expected(list(layouts)[:2],GRID) and len(train)==48,'train coverage')
    require(keys(test)==expected(list(layouts)[2:],(5,selected,12)) and len(test)==96,'check coverage')
    index={(r['model_name'],r['layout'],r['terrain'],r['kd']):r for r in test}
    pairs=[]
    for (m,s,k,a),r in index.items():
        if a!=selected:continue
        for control in (5,12):
            ref=index[m,s,k,control]
            pair=matched(ref,r,src/ref['trace'],src/r['trace'])
            pair.update(model_name=m)
            pairs.append(pair)
    motion_rows=[x for row in test if row['review_ms'] is not None or row['layout']=='P39'
                 for x in details(src,row)]
    for title,items in [('逐圈',train+test),('逐对',pairs),('逐回执',responses),
                        ('逐轮接触',contact),('触发诊断',timeline),('机身轮组差分',motion_rows)]:
        export(root/(title+'.csv'),items)
    new=[r for r in train+test if not r['split'].startswith('prior')]
    meta=dict(selected=selected,stats=stats(train),audit=sha(Path(__file__)),frozen=sha(root/'frozen.json'),
        results={m:{str(k):summary([r for r in test if r['model_name']==m and r['kd']==k])
                 for k in (5,selected,12)} for m in ['sr9','fit1']},
        trials=len(new),reused=len(train)+len(test)-len(new),
        collisions=sum(bool(r['collision']) for r in new),trip=sum(r['trip_ms'] is not None for r in new),
        **{k:sum(r[k] for r in new) for k in ('events','steps','accepted','receipts','rejected','false_accept',
            'false_reject','coverage','stable','sampled_over_60','strict','admissible')})
    write(root/'汇总.json',meta)
    deps=dependencies(src,[PLAN,PLAN.with_name('test_dual.py'),Path(__file__)])
    for p in (fit,base/'SHA256SUMS',other/'SHA256SUMS'):
        deps['full'][p.relative_to(Path.home()/'Workspace/RoboDog').as_posix()]=sha(p)
    write(root/'恢复清单.json',deps)
    print(meta,flush=True)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))

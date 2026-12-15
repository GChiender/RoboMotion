"""Independent audit of staged correction, always preserving the G3 evidence."""
from .guard import HERE,PRIOR,save,sha,read,require
from .debt import ORDER,summarize,decide
from .proof import inputs
from s2r_isolation.score import verify,FIELDS,batch
from s2r_isolation.pins import FRESH as PRIOR_CLOCK
from pathlib import Path
import json,sys

def run(src,dest):
    old,frames,ages=inputs(HERE/'实测')
    hot=read(PRIOR/'处理/交接.csv')[8074:]
    m=json.loads((src/'环境.json').read_text())
    base=json.loads((HERE/'实测/环境.json').read_text())
    require(m['source']==PRIOR_CLOCK and m['plan']==sha(HERE/'chain.md') and m['manifest']==base['manifest'] and
       m['code']=={k:sha(Path(__file__).with_name(k+'.py')) for k in ('chain_engine','debt','cascade')},'setup')
    for a,b in zip(m['models'],base['models'],strict=True):
        require(all(a[k]==b[k] for k in ('gpu','torch','cv','frozen','sizes','transform_min','transform_max')),'host')
        require(all(a[k][u]==b[k][u] for k in ('main','aux') for u in ('before','after','fused')),'model')
    results=[];evidence=[];focused=[]
    for n,(j,mode) in enumerate(ORDER):
        r=read(src/f'窗口{n}.csv')
        ref=read(HERE/'实测'/('窗口0.csv' if j==2576 else '窗口3.csv'))
        verify(r,'overlap',0,[(i+4473+j)%5301 for i in range(392)],
              [x[5]-frames[j+8][5] for x in frames[j:j+392]])
        score,checks=summarize(n,r,ref,hot)
        results.append(score)
        evidence.extend(checks)
        for row in checks:
            if row['seq'] in (2775,2776,2777,8069,8070,8071):focused.append(row)
    decision=decide(results)
    require(json.loads((src/'筛查.json').read_text())==dict(approved=decision,scores=results) and
      (src/'整场.csv').exists()==decision,'precommit')
    dest.mkdir()
    save(dest/'补测.csv',results);save(dest/'邻域.csv',focused);save(dest/'明细.csv',evidence)
    if decision:
        r=read(src/'整场.csv')
        v,_=summarize(6,r,old,hot)
        info,tape=batch('extra','overlap',0,r,frames,[(i+4465)%5301 for i in range(8082)],
            [int(x['due_ns']) for x in old],old,True)
        require(v['late']==info['late'] and v['slack']==info['slack'],'mismatch')
        save(dest/'整段.csv',[info]);save(dest/'交接.csv',tape)
        print(info)
    print(decision,results)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))

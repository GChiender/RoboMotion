"""Validate only after a frozen selection. Retain all sensitivities, no reselection."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,json
import numpy as np
from . import autonomous as a
from .autonomous import (require,write,sha,csv_out,TRAIN,TEST,SHIFT,HISTORY,MS)


def selected(saved,observed):
    require(observed in SHIFT,'clock')
    models={'baseline':('reset',0),'zero_only':('idle',0),'last2s':('recent',0),'all_history':('all',0)}
    for k in ['fixed','selected','adjusted']:
        v=saved[k]
        models[k]=(v['mode'],observed if v['tick']=='prior' else v['tick'])
    models['history_at_prior']=('all',observed)
    models['history_at_selected']=('all',saved['selected']['tick'])
    return models


def comparison(matrix,n,h):
    require(all((n,h,s) in matrix for s in SHIFT),'incomplete grid')
    seq=[matrix[n,h,s][0] for s in SHIFT]
    record=dict(source=n,mode=h,count=len(seq),stable=sum(int(x['stable']) for x in seq))
    for f in ['leg','wheel','yaw','gyro','tilt','loss']:
        data=[x[f] for x in seq]
        for key,q in zip(['min','p50','max'],[0.,.5,1.]):record[f+'_'+key]=float(np.quantile(data,q))
    return record


def details(inputs,save,source,model,mode,tick):
    fn=save/(source+'_'+mode+'_'+str(tick)+'.npz')
    v=dict(np.load(fn))
    sim=v['predict']
    truth=v['actual']
    err=sim-truth
    t=v['board']
    raw,u,y,guard,origin,observed,*_=a.source(inputs,source)
    info=dict(source=source,choice=model,mode=mode,tick=tick,observed=observed,file=fn.name,sha256=sha(fn))
    groups=[('entire',np.ones(len(t),bool))]
    for j,(left,right) in enumerate(v['edges']):
        side='LR'[j] if source.startswith('D') else source[1]
        gates=np.array([left,left+1000*MS,left+3000*MS,left+5000*MS,right-1000*MS,right,right+1000*MS])
        for k,lo,hi in zip(['launch','early','middle','late','release','stop'],gates,gates[1:]):
            groups.append((side+'_'+k,(t>=lo)&(t<hi)))
    out=[]
    for key,use in groups:
        z=np.sqrt(np.mean(err[use]**2,axis=0))
        for j,name in enumerate(a.ARMS):
            out.append(dict(source=source,choice=model,stage=key,n=int(sum(use)),joint=name,rmse=z[j],
                         limit=a.prior.LIMIT[j],within=int(z[j]<=a.prior.LIMIT[j])))
    return info,out


def run(inputs,search,save):
    frozen=sha(search/'freeze.json')
    f=json.loads((search/'freeze.json').read_text())
    require(f['training']==sha(search/'train.json') and f['plan']==sha(search/'plan.json'),'training changed')
    require(json.loads((search/'plan.json').read_text())['script']==sha(Path(a.__file__)),'dynamics changed')
    tr=json.loads((search/'train.json').read_text())
    require(a.rank([r[0] for r in tr])['selected']==f['selected'],'selection')
    save.mkdir()
    names=TRAIN+TEST
    choices={n:selected(f,a.source(inputs,n)[5]) for n in names}
    write(save/'plan.json',dict(freeze=frozen,choices=choices,script=sha(Path(__file__)),
                     check=TEST,training=TRAIN,grid='all, predeclared sensitivity, no reselection'))
    cases=[]
    for n in names:
        for h in HISTORY:
            for k in SHIFT:
                retain=(h,k) in choices[n].values()
                if retain or n in TEST:cases.append((inputs,n,h,k,save if retain else 'metrics'))
    with ProcessPoolExecutor(max_workers=5) as pool:
        trials=list(pool.map(a.run_case,cases))
    require(frozen==sha(search/'freeze.json'),'freeze changed')
    getkey=lambda x:(x[0]['source'],x[0]['mode'],x[0]['tick'])
    matrix={getkey(r):r for r in tr}
    for r in trials:
        key=getkey(r)
        if key in matrix:require(list(r)==matrix[key],'training repeat')
        else:matrix[key]=r
    require(len(matrix)==len(names)*len(HISTORY)*len(SHIFT),'count')
    write(save/'test.json',[v for v in trials if v[0]['source'] in TEST])
    csv_out(save/'网格.csv',[v[0] for v in matrix.values()])
    csv_out(save/'方向.csv',[b for v in matrix.values() for b in v[1]])
    csv_out(save/'敏感性.csv',[comparison(matrix,n,h) for n in names for h in HISTORY])
    summary=[];direction=[];axes=[];manifest=[]
    for name,specs in choices.items():
        for key,(h,s) in specs.items():
            item,stages,errors=matrix[name,h,s]
            summary.append(dict(choice=key,**item))
            direction.extend(dict(choice=key,**v) for v in stages)
            r,rows=details(inputs,save,name,key,h,s)
            axes+=rows;manifest.append(r)
            np.testing.assert_allclose([x['rmse'] for x in rows[:16]],errors,atol=1.e-12,rtol=0)
    for fname,items in [('整段',summary),('初相',direction),('分时逐轴',axes),('轨迹',manifest)]:
        csv_out(save/(fname+'.csv'),items)
    print(len(matrix),len(summary),len(axes),flush=True)


if __name__=='__main__':
    *inputs,search,out=map(Path,sys.argv[1:])
    run(tuple(inputs),search,out)

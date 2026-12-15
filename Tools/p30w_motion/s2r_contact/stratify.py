"""Compare full robot and single-wheel dynamics in identical low- and high-load proxy windows."""
import sys,json
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .selection import W,MS,sha,require,write,LEGS
from . import spin,body,tune
from .transfer import csv_out


def slices(labels):
    return [(k,mode,i) for k in range(4) for mode in [-1,1]
          for a,b in spin.runs(labels[:,k]==mode,17,2) for i in range(a,b-16,16)]


def one(args):
    src,ref,out,name,key,wheels,leg=args
    bot,par=tune.make(wheels,leg)
    x=body.load(src,name)
    values=[]
    segments=slices(x['label'])
    prepared={}
    if name.startswith('D'):
        g=int(name[1])
        turn=2*(g-1)+int(name.endswith('R'))
        with np.load(ref/f'g{g}.npz') as z:
            q=z['items']
            ids=np.flatnonzero(q[:,0]==turn)
            expected=[(k,-1,i) for _,k,i in q[ids]]
            require(expected==[it for it in segments if it[1]==-1],'matched samples')
            for j in ids:
                _,k,i=q[j]
                np.testing.assert_array_equal(z['t'][:,j],x['t'][i:i+17])
                np.testing.assert_array_equal(z['ref'][:,j],x['state'][i:i+17,W[k],1])
                prepared[(k,i)]=z['ref'][1:,j]-z['fit1'][:,j]
    rows=[]
    for k,mode,i in segments:
        tr=body.segment(bot,par,x,i,16,False,True)
        err=tr['q_or_v_error'][:,W[k]]
        force=tr['normal'][:,k]
        v=x['state'][i:i+17,W[k],1]
        record=dict(source=name,key=key,wheel=LEGS[k],mode=mode,begin=int(x['t'][i]),end=int(x['t'][i+16]),
          mse=float(np.mean(err**2)),end_mse=float(err[-1]**2),force_mean=float(force.mean()),load_steps=int(sum(force>=35.)),
          persist_mse=float(np.mean((v[1:]-v[0])**2)),wheel_mse=float(np.mean(prepared[k,i]**2)) if (k,i) in prepared else None)
        rows.append(record)
        values.append(np.array([err,force,v[1:]]))
    path=out/(name+'_'+key+'.npz')
    with path.open('xb') as f:np.savez_compressed(f,records=values,segments=segments)
    return rows,dict(file=path.name,sha256=sha(path),n=len(rows))


def run(src,ref,short,long,out):
    out.mkdir()
    a,b=[json.loads(p.read_text()) for p in (short,long)]
    require(a['wheel']==b['wheel'],'wheel')
    configs=dict(original=([1.,0.,1.,0.,0.],a['control']),wheel=(a['wheel'],a['control']),
                  selected=(a['wheel'],a['legs']),duration=(a['wheel'],b['legs']))
    keys=list(json.loads((src/'inputs.json').read_text())['data'])
    jobs=[(src,ref,out,n,k,*v) for n in keys for k,v in configs.items()]
    write(out/'plan.json',dict(script=sha(Path(__file__)),inputs=sha(src/'inputs.json'),configs=configs,n=len(jobs)))
    with ProcessPoolExecutor(max_workers=7) as pool:results=list(pool.map(one,jobs))
    write(out/'files.json',[x for r,x in results])
    rows=[x for r,q in results for x in r]
    csv_out(out/'逐窗.csv',rows)
    table=[]
    for group in ['D1','D2','C']:
        for mode in (-1,1):
            for key in configs:
                sub=[r for r in rows if r['key']==key and r['mode']==mode and r['source'].startswith(group)]
                rm=lambda field:float(np.mean([r[field] for r in sub])**.5) if sub[0][field] is not None else None
                line=dict(group=group,mode=mode,key=key,count=len(sub),rmse=rm('mse'),end=rm('end_mse'),
                  persistence=rm('persist_mse'),isolated_fit=rm('wheel_mse'),
                  load_fraction=float(np.mean([r['load_steps']/16. for r in sub])))
                table.append(line)
                print(group,mode,key,len(sub),round(line['rmse'],4),round(line['load_fraction'],4))
    csv_out(out/'分载对照.csv',table)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))

"""Freeze C phase and readout coefficients before D12. Archive formal comparisons."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import numpy as np
from s2r_transfer.sessions import DEVICE,SHA,sha
from s2r_response.drive_math import LEG,MS,holds,require
from .torque import choose,surface,feature_set,fit_history,decode_options,replay
from .torque_read import prior,verify,read,NAMES,PINS,OLD


def write(dest,name,rows):
    with (dest/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def freeze(dev):
    hist=fit_history(dev)
    choices={'latest':[(0,0,0)]*16,'sr9':[(4*MS if j%4==0 else 0,0,0) for j in range(16)],
             'five':[(5*MS,0,0)]*16}
    params=[]
    sensitivity=[]
    for width in (3,12):
        grids=[surface(r,width) for r in dev]
        g={k:sum(a[k] for a in grids) for k in grids[0]}
        n=sum(len(r['t'])-width for r in dev)
        for family,allow in [('lag',lambda k:k[1:]==(0,0)),('past',lambda k:max(k[1:])<=0),('offline',lambda k:True)]:
            sub={k:v for k,v in g.items() if allow(k)}
            picks=choose(sub,False)
            choices[family+str(width)]=picks
            for j,axis in enumerate(NAMES):
                k=picks[j]
                near=[a for a in sub if sub[a][j]<=sub[k][j]*1.01**2]
                cover=['|'.join(map(str,sorted({a[u] for a in near}))) for u in range(3)]
                params.append(dict(width=width,family=family,axis=axis,n=n,mit_ns=k[0],q_offset=k[1],dq_offset=k[2],
                    rmse=np.sqrt(sub[k][j]/n),near=len(near),possible_mit_ns=cover[0],possible_q=cover[1],possible_dq=cover[2]))
            if width==12 and family=='past':
                for r,a in zip(dev,grids):
                    other={k:g[k]-a[k] for k in sub}
                    for j,k in enumerate(choose(other,True)):
                        sensitivity.append(dict(omitted=r['key'],axis=NAMES[j],mit_ns=k[0],q_offset=k[1],dq_offset=k[2],
                            test_rmse=np.sqrt(a[k][j]/(len(r['t'])-width)),unchanged=int(k==picks[j])))
    return dict(history=hist,prior=prior(),choices=choices),params,sensitivity


def masks(r):
    n=len(r['t'])
    elapsed=r['t']-r['summary']['start_ns']
    held=r['active']!=np.arange(n)
    return dict(all=np.ones(n,bool),first400=elapsed<400*MS,first4=elapsed<4000*MS,
                held=held,resumed=r['age']>1,fresh=~held&(r['age']==1),**r['groups'])


def comparisons(r,model):
    out=[];axes=[];timing=[]
    options={key:[tuple(v) for v in vals] for key,vals in model['choices'].items()}
    diagnostic=replay(r,model['prior'],model['history'])
    prev=holds(r['state'][:,:,:3])[63:-1]
    gp=np.where(LEG,model['prior']['leg']['hp'],model['prior']['wheel']['hp'])
    diagnostic['adjusted']=diagnostic['prior']+gp*r['z']*(1/prev-1)
    for trim in (12,0):
        sel=slice(None,-trim if trim else None)
        outcols={}
        for name,choices in options.items():
            if not trim and name.startswith('offline'):
                continue
            y,age=decode_options(r,choices,trim)
            outcols[name]=y
            if trim:
                for j,axis in enumerate(NAMES):
                    lag,q,v=choices[j]
                    timing.append(dict(series=r['key'],model=name,axis=axis,lag_ns=lag,q_offset=q,dq_offset=v,
                        mit_age_median_ms=np.median(age[:,j]),mit_age_min_ms=age[:,j].min(),mit_age_max_ms=age[:,j].max(),
                        age_differs_5ms=int(np.sum(age[:,j]!=(r['t'][sel]-r['x'][r['k'][sel]])/MS))))
        outcols.update({k:v[sel] for k,v in diagnostic.items()})
        rows=r['e'][sel]
        for name,y in outcols.items():
            error=y-rows
            for phase,ix in masks(r).items():
                if trim and phase!='all':
                    continue
                ix=ix[sel]
                if not np.any(ix):
                    continue
                err=error[ix]
                times=r['t'][sel][ix]
                common=dict(series=r['key'],trim=trim,phase=phase,model=name,frames=len(err))
                def record(mask,group):
                    err0=err[:,mask]
                    a,b=np.unravel_index(np.argmax(abs(err0)),err0.shape)
                    return dict(**common,axis=group,n=err0.size,
                          rmse=np.sqrt(np.mean(err0**2)),bias=err0.mean(),peak=abs(err0[a,b]),
                          worst_axis=NAMES[np.flatnonzero(mask)[b]],peak_ns=times[a])
                for group,mask in [('leg',LEG),('wheel',~LEG),('RR',np.isin(np.arange(16),[12,13,14]))]:
                    out.append(record(mask,group))
                if phase=='all' or (r['key']=='D12' and phase in ('first4','first400','resumed','held')):
                    for j,axis in enumerate(NAMES):
                        axes.append(record(np.arange(16)==j,axis))
    return out,axes,timing


def dump(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def loadstage(dev):
    items=list(read(dev));sources=[]
    for r in items:
        sources.extend(verify(r))
        r['features'],r['active'],r['age']=feature_set(r)
    return items,sources


def execute(dest):
    dest.mkdir(exist_ok=False)
    dev,src=loadstage(True)
    model,params,sensitivity=freeze(dev)
    lock=dest/'冻结.json'
    dump(lock,dict(device=DEVICE,urdf=SHA,prior=OLD,calibration='C',check='D12 historical only',
                   raw=PINS,model=model))
    write(dest,'选择',params)
    write(dest,'留一段',sensitivity)
    print('C frozen',sha(lock),flush=True)
    model=json.loads(lock.read_text())['model']
    check,src2=loadstage(False)
    write(dest,'分片',src+src2)
    results=[];axes=[];timing=[]
    from .torque_audit import blocks,equal_targets
    write(dest,"逐秒",[b for r in dev+check for b in blocks(r,model)])
    write(dest,"同值",equal_targets(check[0]))
    for r in dev+check:
        a,b,c=comparisons(r,model)
        results.extend(a);axes.extend(b);timing.extend(c)
    write(dest,'阶段',results)
    write(dest,'逐轴',axes)
    write(dest,'时差',timing)
    from .torque_report import render
    (dest/"报告.md").write_text(render(dest))
    print('PASS',len(results),len(axes),len(timing),flush=True)


def main():
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    if not args.verify:
        execute(args.dest)
        return
    with TemporaryDirectory() as d:
        path=Path(d)/'copy'
        execute(path)
        for file in path.iterdir():
            require(sha(file)==sha(args.dest/file.name),'mismatch '+file.name)


if __name__=='__main__':
    main()

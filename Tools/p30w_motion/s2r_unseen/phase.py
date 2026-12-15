"""Leg-only phase comparison on unchanged board clocks. No parameters are fitted."""
from pathlib import Path
import sys

import numpy as np
from s2r_still.real import table, save
from .phase_input import dataset, from_c, from_d, census, require
from .phase_math import event, partition
from .phase_transfer import collect

AXES=('RR','diagonal','FL','FR','RL')
SIGNALS=('feedback','mit','tracking')


def channel(signal,key):
    if key=='diagonal':
        return signal @ np.array([.25,-.25,-.25,.25])
    if key=='three':
        return signal @ np.array([.5,-.25,-.25,0.])
    return signal[:,:,('FL','FR','RL','RR').index(key)]


def measurements(seq,d,name,mask,width):
    leg=d['leg'][:,mask]
    t=d['t'][mask]
    cmd=d['cmd'][mask]
    l4=channel(leg,'diagonal')
    l3=channel(leg,'three')
    for axis in AXES:
        wheels=np.stack([channel(d[k][:,mask],axis) for k in SIGNALS],axis=-1)
        for j,field in enumerate(SIGNALS):
            wheel=wheels[:,:,j]
            values=event(t,l4,wheel,width)
            three=event(t,l3,wheel,width)
            for i,(r,other) in enumerate(zip(values,three,strict=True)):
                sl=slice(i*width,(i+1)*width)
                signed=partition(*wheels[:,sl,1:])
                if j==0:
                    np.testing.assert_allclose(r['mse'],signed['target']+signed['tracking'],atol=1e-11)
                    np.testing.assert_allclose(r['phase']+r['amplitude'],
                                               signed['target_2hz']+signed['tracking_2hz'],atol=1e-11)
                else:
                    signed={k:None for k in signed}
                yield dict(sequence=seq,event=name,n=width,index=i,start_ns=t[sl][0],end_ns=t[sl][-1],
                           command_z=cmd[sl,2].mean(),axis=axis,field=field,**r,
                           three_angle=other['angle'],three=other['aligned'],**signed)


def split(seq,d,width):
    t=d['t']
    masks=d['event_windows']
    use=np.zeros(len(t),bool)
    for mask in masks.values():
        ids=np.flatnonzero(mask)
        use[ids[:len(ids)//width*width]]=True
    keep=np.any(list(masks.values()),axis=0)
    for tag,m in [('all',np.ones(len(t),bool)),('windows',use),('tail',keep&~use),('other',~keep)]:
        for axis in AXES:
            fb,mit,tracking=[np.diff(channel(d[x],axis),axis=0)[0,m] for x in SIGNALS]
            np.testing.assert_allclose(fb,mit+tracking,atol=1e-13)
            yield dict(sequence=seq,n=width,part=tag,axis=axis,count=m.sum(),mse=np.mean(fb**2),
                       sse=np.sum(fb**2),target=np.mean(fb*mit),tracking=np.mean(fb*tracking))


def average(rows,name):
    def avg(k):
        return np.mean([r[k] for r in rows]) if rows[0][k] is not None else None
    prior=[r for r in rows if r['prior'] is not None]
    base=dict(sequence=rows[0]['sequence'],event=name,n=rows[0]['n'],axis=rows[0]['axis'],field=rows[0]['field'])
    terms={k:avg(k) for k in ['mse','bias','amplitude','phase','residual','target','tracking','target_2hz','tracking_2hz']}
    np.testing.assert_allclose(sum(terms[k] for k in ['bias','amplitude','phase','residual']),terms['mse'],atol=1e-10)
    out=dict(**base,count=len(rows),**terms,rmse=np.sqrt(avg('mse')),aligned=np.sqrt(avg('aligned')),
             opposite=np.sqrt(avg('opposite')),three=np.sqrt(avg('three')),
             better=sum(int(r['aligned']<r['mse']) for r in rows),leg_min=min(r['leg_min'] for r in rows),
             prev_n=len(prior),prev_base=None,prev=None,prev_better=0)
    if prior:
        out.update(prev_base=np.sqrt(np.mean([r['mse'] for r in prior])),
                   prev=np.sqrt(np.mean([r['prior'] for r in prior])),
                   prev_better=sum(int(r['prior']<r['mse']) for r in prior))
    return out


def run(dest):
    meta=census()
    blocks=[]
    totals=[]
    covers=[]
    inputs=[]
    for source in (from_d,from_c):
        d,src=dataset(*source())
        seq=src['key']
        inputs.append(src)
        for width in (50,100):
            ledger=list(split(seq,d,width))
            covers.extend(ledger)
            rows=[]
            for name,mask in d['event_windows'].items():
                rows.extend(measurements(seq,d,name,mask,width))
            blocks.extend(rows)
            for axis in AXES:
                parts={r['part']:r for r in ledger if r['axis']==axis}
                require(sum(x['count'] for k,x in parts.items() if k!='all')==parts['all']['count'],'support')
                np.testing.assert_allclose(sum(x['sse'] for k,x in parts.items() if k!='all'),parts['all']['sse'])
                for field in SIGNALS:
                    pool=[r for r in rows if r['axis']==axis and r['field']==field]
                    roll=average(pool,'all')
                    if field=='feedback':
                        np.testing.assert_allclose(roll['mse'],parts['windows']['mse'])
                    totals.append(roll)
                    for name in d['event_windows']:
                        totals.append(average([r for r in pool if r['event']==name],name))
    require(census()==meta,'source drift')
    save(dest/'输入.json',dict(source=meta,streams=inputs))
    slopes,transfer=collect(blocks)
    for file,records in [('覆盖',covers),('分窗',blocks),('汇总',totals),('漂移',slopes),('跨段',transfer)]:
        table(dest/(file+'.csv'),records)
        print(file,len(records),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))

"""Compare harmonic phase on uninterrupted full-scale P30W wheel velocity request plateaus."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def phase(t,measured,predicted):
    signals=np.stack((measured,predicted),axis=1)
    if (len(t)<350 or not np.all(np.isfinite(signals)) or
            not np.all(np.abs(np.diff(t)-.02)<.001) or np.any(signals.std(0)<1e-5)):
        raise ValueError('need uninterrupted nonconstant plateaus')
    grid=np.arange(1000,4001)*.001
    spectra=np.exp(-2j*np.pi*np.outer(grid,t))@((signals-signals.mean(0))*np.hanning(len(t))[:,None])
    fa,fb=grid[abs(spectra).argmax(axis=0)]
    centers=np.arange(t[0]+1.,t[-1]-1.,.5)
    relative=[]
    for center in centers:
        w=.5+.5*np.cos(np.pi*np.clip(t-center,-1.,1.))
        z=(w*np.exp(-2j*np.pi*fa*t))@(signals-np.average(signals,weights=w,axis=0))
        if np.min(abs(z))<1e-4:
            raise ValueError('weak harmonic')
        relative.append(np.angle(z[1]*np.conj(z[0])))
    phi=np.degrees(np.unwrap(relative))
    return dict(measured_hz=fa,predicted_hz=fb,span_s=centers[-1]-centers[0],
                start_deg=phi[0],end_deg=phi[-1],advance_deg=phi[-1]-phi[0])


def inspect(out):
    doc=json.loads((out/'scores.json').read_text())
    rows=[]
    for name in ('first','second'):
        source=out/(name+'.npz')
        if hashlib.sha256(source.read_bytes()).hexdigest()!=doc['pairs'][name]['sha256']:
            raise ValueError('changed replay')
        with np.load(source,allow_pickle=False) as data:
            z=dict(data)
        for direction,sign in [('CCW',1),('CW',-1)]:
            selected=z['valid']&z['full']&(z['filtered_yaw']*sign>0.)
            t=z['t_ns'][selected]
            t=(t-t[0])/1e9
            for method in ('teacher','closed_loop'):
                for i in range(12,16):
                    r=phase(t,z['actual'][selected,i,1],z[method][selected,i,1])
                    rows.append(dict(group=name,direction=direction,method=method,
                                     joint=z['axis_names'][i],samples=len(t),**r))
    csvfile=out/'phase.csv'
    with csvfile.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with csvfile.open(encoding='utf-8-sig') as f:
        if list(csv.DictReader(f))!=[{k:str(v) for k,v in row.items()} for row in rows]:
            raise ValueError('phase CSV mismatch')


if __name__=='__main__':
    inspect(Path(sys.argv[1]))

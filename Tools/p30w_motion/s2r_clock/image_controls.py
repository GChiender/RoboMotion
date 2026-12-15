"""Synthetic identification check on the real motion and two timestamp grids. No new fit."""
from pathlib import Path
import json,sys
import numpy as np
from .image import arg
from .image_run import validate,inputs,source,direct,offline,table,index,C,EDGES
from .image_regions import LOCK


def pair(x,dx,u,du,mask):
    return direct(x,dx,u,du,mask)[0],direct(u,du,x,dx,mask)[0]


def controls(root):
    lock=json.loads((root/'D1冻结.json').read_text())
    validate(lock['data'],LOCK)
    if lock['sha256']!=LOCK or lock['data']['source']!=source():raise ValueError('different model')
    rows=[]
    for split in ['D1','D2']:
        channels,gyro,_=inputs(split)
        a,b=[channels[k] for k in C]
        for diff in [-20,-10,-5,0,5,10,20]:
            dt=lock['data']['fixed']['common']
            ideal=[]
            for ch,offset in zip((a,b),(dt+diff,dt)):
                t=ch['t']+offset*1_000_000
                ideal.append(gyro.integrate(t[:-1],t[1:]))
            for label in ('edge',*EDGES):
                mask=a['mask'][label]
                forward,reverse=pair(a['t'],ideal[0],b['t'],ideal[1],mask)
                recovered=[arg((ch['p'][:,mask]-x[mask])**2) for ch,x in zip([a,b],ideal)]
                if recovered!=[dt+diff,dt]:raise ValueError('wrong offset')
                row=dict(split=split,region=label,synthetic_additional_ms=diff,
                         gyro_recovery_ms=recovered[0]-recovered[1],direct0_ms=forward,direct2_ms=reverse,
                         direct0_error_ms=forward-diff,direct2_error_ms=reverse+diff)
                rows.append(row)
                if label=='edge':print(split,diff,forward,reverse)
    table(root/'理想错位对照.csv',rows)


if __name__=='__main__':
    offline()
    controls(Path(sys.argv[1]))

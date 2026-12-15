"""Diagnostic input similarity only. No resampled control supplied to any simulator."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from s2r_transfer import sessions as s


def extract_targets(t,mit,start,up):
    width = 9_000_000_000 if up else 6_750_000_000
    u = np.arange(0,width,2_000_000,dtype=np.int64)
    ix = (t>=start-10_000_000) & (t<=start+width+10_000_000)
    clock = t[ix]-start
    s.require(clock[0]<=0 and clock[-1]>=u[-1] and np.diff(clock).min()>0 and
              np.diff(clock).max()<=4_000_000,'target coverage')
    return np.stack([np.interp(u,clock,y) for y in mit[ix][:,s.LEGS,0].T],axis=1)


def report(folder):
    previous=s.BASE/'P30W_运动采集'/s.SOURCES['C'][0]/'离线仿真/跨场同指令验证_01/输入'
    source=previous/'A.npz'
    frozen=json.loads((previous/'A.json').read_bytes())
    s.require(s.sha(source)==frozen['native_sha256']=='5f8fa3739b2ce7965c5d58d29752b9a4d69fe9545c8fdc2a50a2f7485f1faa6d',
              'historical A')
    with np.load(source,allow_pickle=False) as pool:
        values=pool['raw_target']
        clock=pool['raw_target_send_ns']
        s.require(pool['joint_names'].tolist()==s.NAMES and
                  pool['target_fields'].tolist()==s.FIELDS['target'].split(),'legacy layout')
    stand=np.all(np.abs(values[:,s.LEGS,0]-np.tile([0.,.8,-1.5],4))<1e-9,axis=1)
    leaves=np.flatnonzero(stand[:-1] & ~stand[1:])+1
    anchors=frozen['anchors']
    references={}
    for n,a in enumerate(anchors,1):
        sit=clock[leaves[clock[leaves]>a][0]]
        references['A'+str(n)]={True:int(a),False:int(sit)}
    rows=[]
    for name in s.CASES:
        with np.load(folder/(name+'.npz'),allow_pickle=False) as pool:
            d=dict(pool)
        a=int(d['start_ns'])
        d_clock=d['target_board_ns']
        v=d['target']
        bounds=[(False,a)]
        if name=='A0':
            common,u,r=np.intersect1d(clock,d_clock,return_indices=True)
            s.require(len(common)>0 and np.array_equal(values[u],v[r]),'overlap mismatch')
            print('A0 overlap with archived A',len(common),'MIT rows, span',common[0],common[-1])
            standing=np.flatnonzero(np.all(np.abs(v[:,s.LEGS,0]-np.tile([0.,.8,-1.5],4))<1e-9,axis=1))
            s.require(np.all(np.diff(standing)==1),'unique A0 stand')
            print('A0 stand',d_clock[standing[0]],'sit',d_clock[standing[-1]+1])
            bounds=[(True,a),(False,int(d_clock[standing[-1]+1]))]
        for up,start in bounds:
            pred=extract_targets(d_clock,v,start,up)
            for ref,b in references.items():
                truth=extract_targets(clock,values,b[up],up)
                diff=pred-truth
                rows.append(dict(candidate=name,event='rise' if up else 'sit',
                    anchor_ns=start,reference=ref,reference_anchor_ns=b[up],
                    samples=len(diff),rmse_rad=float(np.sqrt(np.mean(diff**2))),
                    max_abs_rad=float(np.abs(diff).max())))
    with (folder/'leg_target_comparison.csv').open('x',newline='') as fp:
        csvout=csv.DictWriter(fp,fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)


if __name__=='__main__':
    report(Path(sys.argv[1]))

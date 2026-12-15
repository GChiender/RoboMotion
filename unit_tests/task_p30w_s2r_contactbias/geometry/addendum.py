"""Chronological and exact coordinate composition checks, after primary split."""
from pathlib import Path
import sys
import numpy as np
from s2r_contactbias.geometry_run import Geometry,SOURCE,_load,edge,score,unit,dump,fit_rot,angle,LEGS,s,HERE,need,zero_fit,calf_shift
from stats import read

def main(p):
    need(p.parent==HERE,'destination')
    source=read(p,'姿态')
    poses=read(p,'关节')
    g=Geometry(_load(SOURCE)[1]['ref_j'].model)
    def decode(r):
        key=r['sample']
        rows=[v for v in poses if v['sample']==key]
        need([v['joint'] for v in rows]==s.NAMES,'axis')
        q=np.array([float(v['q_median']) for v in rows])
        u=np.array([float(r[k]) for k in ('ux','uy','uz')])
        n=np.array([float(r[k]) for k in ('nx','ny','nz')])
        yaw=np.radians(float(r['yaw_deg']))
        lateral=unit(np.array([0.,u[2],-u[1]]))
        row=np.cos(yaw)*np.cross(lateral,u)-np.sin(yaw)*lateral
        R=np.stack([row,np.cross(u,row),u])
        np.testing.assert_allclose(R[2],u,rtol=0,atol=2e-14)
        return key,(q,R,u,n)
    facts=dict(map(decode,source))
    early=sorted([r for r in source if r['kind'] in ['reference','open']],key=lambda r:int(r['start_ns']))
    later=[r for r in source if r['kind']=='Cturn_aborted']
    first=early[0]['sample']
    need(first=='右横移_001' and int(early[-1]['end_ns'])<min(int(x['start_ns']) for x in later),'chronology')
    q,_,u,n=facts[first]
    P,_,_=fit_rot(u,n)
    offsets=[zero_fit(lambda v:edge(*g(calf_shift(q,v)),j),4) for j in (u,n)]
    allrows=[]
    for r in source:
        key=r['sample']
        x,R,base,_=facts[key]
        group='first' if key==first else 'open' if r in early else r['kind']
        for arm,rot,shift in [('sr9',np.eye(3),np.zeros(4)),('fixed',P,np.zeros(4)),('calf',np.eye(3),offsets[0]),('combined',P,offsets[1])]:
            h=edge(*g(calf_shift(x,shift)),rot@base)*1000
            allrows.append(dict(sample=key,session=r['session'],kind=group,arm=arm,**score(h)))
    dump(p/'时间首窗.csv',allrows)
    # Check exact left & right frame rotations against the first-order fit.
    rows=[v for v in read(p,'留组') if v['mode']=='both' and v['held']=='future']
    b,w=np.array([float(rows[0][k]) for k in ('bx','by')]), np.array([float(rows[0][k]) for k in ('wx','wy')])
    ez=np.eye(3)[2]
    def normal(z):return np.r_[z,np.sqrt(1-z@z)]
    B=fit_rot(ez,normal(b))[0]
    W=fit_rot(ez,normal(w))[0].T
    checks=[]
    for r in rows:
        key=r['sample']
        q,R,base,_=facts[key]
        linear=normal(base[:2]+b+R[:2,:2].T@w)
        exact=(W@R@B.T)[2]
        h=edge(*g(q),exact)*1.e3
        raw=np.array([float(r[c]) for c in LEGS])
        np.testing.assert_allclose(edge(*g(q),linear)*1.e3,raw,atol=1.e-9,rtol=0)
        checks.append(dict(sample=key,angle_deg=angle(linear,exact),max_mm=abs(h-raw).max(),**score(h)))
    dump(p/'旋转复核.csv',checks)
if __name__=='__main__':main(Path(sys.argv[1]))

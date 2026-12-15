"""Clip-weighted results. No diagnostic below is fed back into the simulation."""
import sys
from pathlib import Path
from collections import defaultdict
from .phase_math import weighted,paired

def seed(r):return r['clip'],int(r['seed_ns'])
def audit_pair(keys,rows):
    grouped=defaultdict(list)
    for r in rows:grouped[seed(r)].append(r)
    if not keys or len(keys)!=len(grouped) or set(keys)!=set(grouped):raise ValueError('coverage')
    for group in grouped.values():
        if (sorted(v['arm'] for v in group)!=['four','gap120'] or
            len({(v['history'],v['command']) for v in group})!=1):raise ValueError('history/control')
    return len(keys)

def fields(rows,col):
    d={}
    for r in rows:d.setdefault(r['clip'],[]).append(float(r[col]))
    return d

MODES=('common','left','front','diagonal')
def metrics(rows):
    out={k:weighted(fields(rows,k)) for k in ('hip',*MODES,'leg8','wheel','gyro','tilt','hip_FL','hip_FR','hip_RL','hip_RR')}
    for k in MODES:out['share_'+k]=(out[k]/out['hip'])**2
    out['n']=len(rows)
    out['clips']=len(fields(rows,'hip'))
    out['worst_over_20']=sum(float(r['worst'])>.02 for r in rows)
    # Sign at t0 vs mean simulated load in that interval, not a contact measurement.
    qty=[float(r['diag_mm'])*float(r['sim_diag_N']) for r in rows if abs(float(r['diag_mm']))>=5]
    out['load_known']=len(qty)
    out['load_same']=sum(v>0 for v in qty)
    return out

def summary(src):
    from s2r_hipphase.source import read,dump,require,put,sha
    from s2r_transfer.sessions import SHA,URDF
    from .phase_run import BINS
    require(sha(URDF)==SHA,'original URDF')
    cut=read(src/'切点.csv')
    tr=read(src/'轨迹.csv')
    starts=[seed(v) for v in cut]
    audit_pair(starts,tr)
    pre={seed(v):v for v in cut}
    bins=defaultdict(dict)
    post=read(src/'分段.csv')
    for r in post:
        k=seed(r)
        require(all(r[f]==pre[k][f] for f in ('shift','cohort','ms0')),'metadata')
        ix=r['arm'],int(r['lo']),int(r['hi'])
        require(k not in bins[ix],'duplicate segment')
        bins[ix][k]=dict(**r,**{f:pre[k][f] for f in ('group','thin','thick','wheel','diag_mm') if f!='wheel'},
                         mit_label=pre[k]['wheel'])
    require(len(bins)==2*len(BINS) and all(set(v)==set(starts) for v in bins.values()),'segments')
    curves=[];compare=[];pair_rows=[]
    for cohort in ('pure','turn','other'):
        for shift in [0,150,300,450,-1]:
            keys=[seed(r) for r in cut if r['cohort']==cohort and (shift==-1 or int(r['shift'])==shift)]
            for arm in ('four','gap120'):
                for lo,hi in BINS:
                    cell=dict(cohort=cohort,shift=shift,arm=arm,lo=lo,hi=hi)
                    rows=[bins[arm,lo,hi][k] for k in keys]
                    curves.append(dict(**cell,**metrics(rows)))
                    if arm=='four' or not (lo==0 or (lo,hi) in [(120,240),(240,480)]):continue
                    for method in ('group','thin','thick','mit_label'):
                        by=defaultdict(list)
                        for r in rows:by[r[method]].append(r)
                        for label,sub in by.items():
                            compare.append(dict(**cell,method=method,label=label,**metrics(sub)))
                        a,c=[fields(by[k],'hip') for k in ('sustained','switch')]
                        shared=sorted(set(a)&set(c))
                        for scope in ['all',*shared]:
                            aa,cc=(a,c) if scope=='all' else ({scope:a[scope]},{scope:c[scope]})
                            n,l,m,v=paired(aa,cc)
                            pair_rows.append(dict(**cell,method=method,clip=scope,paired=n,
                                sustained_n=sum(len(aa[k]) for k in aa if k in cc),
                                switch_n=sum(len(cc[k]) for k in cc if k in aa),
                                sustained=l,switch=m,sustained_larger=v))
    cols={'增长':curves,'候选':compare,'片内':pair_rows}
    for file,rows in cols.items():dump(src/(file+'.csv'),rows)
    put(src/'摘要.json',dict(rows={k:len(v) for k,v in dict(切点=cut,轨迹=tr,分段=post,**cols).items()},
        stats=sha(Path(__file__)),urdf=SHA,coverage={str(i):sum(int(r['shift'])==i for r in cut) for i in (0,150,300,450)}))
if __name__=='__main__':summary(Path(sys.argv[1]))

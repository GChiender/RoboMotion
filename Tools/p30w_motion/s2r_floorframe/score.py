"""Clip-equal comparisons, separate short and unbroken simulation evidence."""
from .source import *
from s2r_contactbias.score import partition,LEGS,METRICS,equal,select
from collections import defaultdict
import numpy as np,sys
FIELDS=('hip','leg8','wheel','gyro','tilt','common','left','front','diagonal')
LIMITS={k+'_'+z:v for k,v in [('hip',.02),('thigh',.02),('calf',.02),('speed',.15),('gyro',.05)]
            for z in ('xyz' if k=='gyro' else LEGS)}
LIMITS['tilt']=1.
def collect(main,early):
    parts=defaultdict(list)
    pools=partition(main)
    def add(rows,scope):
        for r in rows:
            names=[n for n,v in pools.items() if r['clip'] in v] if scope=='CD' else ['pure',r['direction']]
            for k in names:
                key=(r.get('window',scope),int(r['shift']),int(r['ms']) if r['shift']!='-1' else -1,k,r['arm'])
                parts[key].append(r)
    add(main,'CD');add(early,'B')
    groups={};axes=[];checks=[]
    for key,rows in sorted(parts.items()):
        window,shift,ms,k,arm=key
        base=parts[window,shift,ms,k,'half']
        require([(r['clip'],r['seed_ns']) for r in rows]==[(r['clip'],r['seed_ns']) for r in base],'support')
        row=dict(window=window,shift=shift,ms=ms,cohort=k,arm=arm,windows=len(rows),clips=len(set(x['clip'] for x in rows)))
        means={field:equal(rows,field) for field in FIELDS}
        groups[key]=dict(**row,**means,over=sum(float(x['worst'])>.02 for x in rows),
              all_ok=sum(all(float(x[n])<=v for n,v in LIMITS.items()) for x in rows),
              wins=sum(float(x['hip'])<float(y['hip']) for x,y in zip(rows,base)))
        if k not in ('left','right'):
            for n,v in LIMITS.items():
                axes.append(dict(**row,axis=n,limit=v,rmse=equal(rows,n),over=sum(float(x[n])>v for x in rows)))
    for (window,shift,ms,k,arm),r in groups.items():
        if k!='pure' or arm=='half':continue
        def delta(c,n):return groups[window,shift,ms,c,arm][n]/groups[window,shift,ms,c,'half'][n]-1
        sides={c:delta(c,'hip') for c in ('left','right') if (window,shift,ms,c,arm) in groups}
        values={(c,n):delta(c,n) for c in (('pure','other','D') if window=='CD' else ('pure',)) for n in METRICS}
        valid=len(sides)==2
        ok=select(sides,values) if window=='CD' else valid and max(sides.values())<0 and max(values.values())<=.10
        pair=max(values,key=values.get)
        checks.append(dict(window=window,shift=shift,ms=ms,arm=arm,left=sides.get('left'),right=sides.get('right'),
            worst=values[pair],cohort=pair[0],metric=pair[1],valid=int(valid),passed=int(ok) if valid else None))
    return list(groups.values()),axes,checks

def clocks(items):
    reports=[]
    for tag in ('sync','raw','policy'):
        for i in range(1,6):
            k='B%02d'%i
            rows=[r for r in items if r['method']==tag and r['clip']==k]
            if not rows:continue
            clean=[r for r in rows if r['segments']=='1']
            out=dict(method=tag,clip=k,n=len(rows),single=len(clean),missing=sum(r['segments']=='0' for r in rows),
                  multiple=sum(int(r['segments'])>1 for r in rows),outside=sum(int(r['extra']) for r in rows))
            for m in ['enter','exit']:
                x=[float(r[m+'_ms']) for r in clean]
                for label,f in [('min',min),('median',np.median),('max',max)]:out[m+'_'+label]=f(x) if x else None
            reports.append(out)
    return reports
def run(dest,root=HERE):
    groups,axes,checks=collect(read(root/'物理/逐窗.csv'),read(root/'早场/逐窗.csv'))
    dest.mkdir()
    dump(dest/'分组.csv',groups);dump(dest/'逐轴.csv',axes);dump(dest/'初筛.csv',checks)
    dump(dest/'时序.csv',clocks(read(root/'指令/模式.csv')))
    for r in groups:
        if r['cohort']=='pure' and r['ms'] in (480,-1) and r['shift']<=0 and r['arm'] in ('half','mix','mix55','smooth'):
            print(r['window'],r['ms'],r['windows'],r['arm'],*[round(r[k],5) for k in FIELDS[:5]+('diagonal','over','all_ok')])
if __name__=='__main__':run(Path(sys.argv[1]))

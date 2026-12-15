import sys,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
def table(file):
    with (root/file).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def mapped(file,keys):
    t=table(file)
    x={tuple(r[k] for k in keys.split()):r for r in t}
    assert len(t)==len(x)
    return x
measure=mapped('分段.csv','source mode ms')
axes=mapped('分轴.csv','source mode ms axis')
paired=mapped('配对区间.csv','source mode ms axis')
frozen=json.loads((root/'冻结.json').read_text())
groups=defaultdict(list)
limits=np.r_[np.tile([.02,.02,.02,.15],4),[.05]*3]
peak=0.
def ck(r,k,x):
    global peak
    diff=abs(float(r[k])-x)
    assert diff<1.e-10,(k,diff)
    peak=max(peak,diff)
for stage in ('开发','复验'):
    for row in table(stage+'/轨迹.csv'):
        with np.load(root/stage/row['file']) as f:
            x=f['sim'][:,:,1:]
            labels=[*f['joint_names'],'gx','gy','gz']
            idx=[list(f['axis_names']).index(n)+(26 if 'foot' in n else 10) for n in labels[:16]]+[7,8,9]
            truth=np.concatenate([f['actual'],f['gyro']],axis=2)
            groups[row['source']].append((x[:,:,:,idx]-truth[:,None])**2)
            models=list(f['modes'])
def rms(y):return y.mean()**.5
wheel=np.arange(3,16,4)
leg=np.delete(np.arange(16),wheel)
for source,arr in groups.items():
    d=np.concatenate(arr)
    rng=np.random.default_rng(601222)
    blocks=[]
    for a in arr:
        n=len(a)
        r=rng.integers(n,size=(2000,(n+4)//5))
        selected=(r[:,:,None]+np.arange(5))%n
        blocks.append(selected.reshape(2000,-1)[:,:n]+sum(len(v)for v in arr[:len(blocks)]))
    ix=np.hstack(blocks)
    for k,mode in enumerate(models):
        for j in range(10):
            key=(source,mode,str(20*(j+1)))
            r=measure.pop(key)
            sq=d[:,k,j]
            values=sq.mean(0)**.5
            assert len(d)==int(r['n'])
            for a,v,l in zip(labels,values,limits,strict=True):
                z=axes.pop((*key,a));ck(z,'rmse',v)
                assert int(z['passed'])==int(v<=l) and float(z['limit'])==l
            for a,v in dict(leg=rms(sq[:,leg]),wheel=rms(sq[:,wheel]),gyro=rms(sq[:,16:]),
                leg_max=max(values[leg]),wheel_max=max(values[wheel]),gmax=max(values[16:]),
                passed=sum(values[:16]<=limits[:16]),wheels_ok=sum(values[wheel]<=limits[wheel]),
                legs_ok=sum(values[leg]<=limits[leg]),gyro_ok=sum(values[16:]<=limits[16:])).items():ck(r,a,v)
            if j not in (4,9) or mode not in [frozen['selected'],frozen['diagnostic']]:continue
            def extend(s):return np.c_[s,s[:,leg].mean(1),s[:,wheel].mean(1),s[:,16:].mean(1)]
            b,c=extend(d[:,0,j]),extend(sq)
            dif=c[ix].mean(1)**.5-b[ix].mean(1)**.5
            for i,label in enumerate(labels+['leg','wheel','gyro']):
                z=paired.pop((*key,label));low,high=np.percentile(dif[:,i],[2.5,97.5])
                for a,v in dict(p025=low,p975=high,delta=rms(c[:,i])-rms(b[:,i]),wins=sum(c[:,i]<b[:,i]),losses=sum(c[:,i]>b[:,i])).items():ck(z,a,v)
assert not axes and not measure and not paired
print('28500 axes, 1500 summaries, 528 paired intervals; maximum absolute discrepancy',peak)

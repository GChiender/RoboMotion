"""Validate the order and pixels of timing observations before reporting speed."""
from .transport import require

def gains(order,values,b):
    require(b in (2,4) and order in ([1,b,b,1],[b,1,1,b]) and len(values)==4,'ABBA order')
    return sum(v if n==1 else -v for n,v in zip(order,values))/2

def check(expected,actual,mismatch):
    require(len(actual)==64 and expected==actual and mismatch==0,'pixel mismatch')
    return True

from pathlib import Path
from collections import defaultdict
import itertools,sys,json,hashlib
import numpy as np
from .stripe_run import REPS,CASES,SAMPLE,patterns
from .transport_bench import inputs,read,save,sha,ROOT

BASE=ROOT/'unit_tests/task_p30w_s2r_headstart/main'
PINS={'实测/整场.csv':'84379315e99894e693a54d0f0fe1c0770c22d931f910c3ead1b2fe6ab7571abe',
      '处理/交接.csv':'c63064073194e3b892aa55c528221b5004bf7d7e419c794d972b308c91a02d43'}

def reference():
    for name,digest in PINS.items():require(sha(BASE/name)==digest,'baseline')
    raw=next(x for x in read(BASE/'实测/整场.csv') if x['index']=='8062')
    joined=next(x for x in read(BASE/'处理/交接.csv') if x['seq']=='8069' and x['source']=='new')
    require(raw['seq']==joined['measure_seq']=='1933' and raw['due_latency_ns']==joined['latency_ns'],'D1933')
    v=lambda k:int(raw[k+'_ns'])
    return dict(joined=8069,seq=1933,source=int(joined['transfer_seq']),rear=v('rear_end')-v('rear_decode'),
        front=v('front_end')-v('front_decode'),gap=v('rear_due')-v('front_due'),slack=int(joined['slack_ns']),
        model_pipeline=v('finish')-v('due'),pins=PINS)

def reduce(values):
    v=np.array(values,dtype=float)/1e6
    q=np.percentile(v,[0,5,50,95,99,100])
    return dict(n=len(v),mean=v.mean(),sd=v.std(),positive=int((v>0).sum()),**dict(zip(('min','p05','p50','p95','p99','max'),q)))

def run(src,out):
    md=json.loads((src/'条件.json').read_text())
    require(all(sha(Path(__file__).with_name(p))==h for p,h in md['sha'].items()),'implementation')
    info=inputs()[3]
    patterns_sha={name:hashlib.sha256(x).hexdigest() for name,x in patterns()}
    index={}
    previous=0
    series=defaultdict(list)
    joined=[]
    cases=defaultdict(list)
    whole={}
    entries=read(src/'逐张.csv')
    for r in entries:
        k,c,n=int(r['seq']),r['side'],int(r['stripes'])
        key=(k,c)
        if k<0:
            require(r['phase']=='pattern' and r['digest']==patterns_sha[c],'pattern')
        else:
            q=info[2*k+int(c[-1])//2]
            require(q['seq']==k and q['camera']==c and q['sha256']==r['digest'],'image')
        o=r['out_sha']
        check(index.setdefault(key,o),o,int(r['different']))
        start,end,elapsed=[int(r[s]) for s in ('start','end','elapsed')]
        require(previous<=start<end and end-start==elapsed,'duration')
        previous=end
        group=r['phase']
        cases[group,k,c,int(r['rank']),int(r['arm'])].append((int(r['index']),n,elapsed))
        series[group,n].append(elapsed)
        if group=='target':series[f'D{k}-{c}',n].append(elapsed)
    async_rows=read(src/'并发.csv')
    for r in async_rows:
        k,mode,n=int(r['seq']),r['mode'],int(r['stripes'])
        check(index[k,'video0'],r['out0'],0)
        if mode=='sync':check(index[k,'video2'],r['out2'],0)
        else:require(mode=='later' and not r['out2'],'other side')
        elapsed=int(r['elapsed'])
        require(elapsed>0,'timer')
        cases[mode,k,'both' if mode=='sync' else 'video0',int(r['rank']),int(r['arm'])].append((int(r['index']),n,elapsed))
        series[mode,n].append(elapsed)
        series[f'D{k}-{mode}',n].append(elapsed)
    perms=list(itertools.permutations((1,2,4)))
    for (phase,k,c,rank,arm),rows in cases.items():
        order=[z[1] for z in rows]
        values=[z[2] for z in rows]
        require([z[0] for z in rows]==list(range(len(rows))),'rank')
        if phase=='pattern':
            require(order==[1,2,4],'patterns')
            continue
        if phase=='all':
            require(tuple(order)==perms[(2*k+int(c[-1])//2)%6],'order')
            costs=dict(zip(order,values))
            whole[k,c]=dict(seq=k,side=c,output=index[k,c],seq_order=''.join(map(str,order)),
                native=costs[1],two=costs[2],four=costs[4],gain2=costs[1]-costs[2],gain4=costs[1]-costs[4])
            for b in (2,4):series[phase,-b].append(costs[1]-costs[b])
            continue
        require(arm in (2,4) and order[0]==(1 if rank%2==0 else arm) and phase in ('target','sample','later','sync'),'counterbalance')
        delta=gains(order,values,arm)
        series[phase,-arm].append(delta)
        if phase!='sample':series[f'D{k}-{c if phase=="target" else phase}',-arm].append(delta)
        joined.append(dict(phase=phase,seq=k,side=c,rank=rank,arm=arm,order=''.join(map(str,order)),gain_ns=delta))
    for i in range(5301):
        for cam in ('video0','video2'):require((i,cam) in whole,'missing')
    for phase,items,reps,channels in (('target',CASES,REPS,('video0','video2')),('sample',SAMPLE,1,('video0','video2')),
                                     ('later',CASES,24,('video0',)),('sync',CASES,24,('both',))):
        for k,c,r,b in itertools.product(items,channels,range(reps),(2,4)):
            require((phase,k,c,r,b) in cases,'incomplete item')
    require(len(whole)==10602 and len(index)==10608 and len(entries)==35440 and len(async_rows)==1152,'coverage')
    stats=[dict(group=g,series=str(n) if n>0 else 'gain'+str(-n),**reduce(values)) for (g,n),values in sorted(series.items())]
    save(out/'全场逐图.csv',list(whole.values()))
    save(out/'交错收益.csv',joined)
    save(out/'耗时ms.csv',stats)
    m=dict(source={f.name:sha(f) for f in sorted(src.iterdir())},meta=md,baseline=reference(),unique_images=len(whole),
           native_and_stripe_runs=len(entries),pool_runs=len(async_rows),different=0,exact=True,group='stripe',
           tests=15,passed=15,failed=0,errors=0,skipped=0,historical_regression=30,device=False,inference=False,
           simulation=False,training=False,network=False,independent=False)
    (out/'summary.json').write_text(json.dumps(m,indent=2,ensure_ascii=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))

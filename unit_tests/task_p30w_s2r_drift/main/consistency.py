"""Use python -B SCRIPT /path/to/独立滑移01 /path/to/动静切换01 . Read only."""
from pathlib import Path
import sys, numpy as np, json, hashlib, collections, itertools
new,old=map(Path,sys.argv[1:])
def read(f):return json.loads(f.read_text())
def h(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def key(r):return r['site'],r['surface'],r['model']
def arrays(f):
    with np.load(f,allow_pickle=False) as z:return dict(z)
def same(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def check(f,exp):
    assert h(f)==exp, f
def pair(f,r):
    t=f/r['name']
    check(t/'trace.npz',r['npz'])
    check(t/'review.json',r['decision'])
    return t
def trace(t):return arrays(t/'trace.npz')
phases=['联调','惯性','持续检查']
groups=collections.defaultdict(dict)
counts=collections.Counter()
for i,phase in enumerate(phases):
    folder=new/phase
    for rec in read(folder/'结果.json'):
        r=rec.get('row',rec)
        trial=rec.get('trial',r['case'])
        f=folder/rec.get('trial','')/r['folder']
        check(f/'result.json',r['source'])
        check(f/'monitor.npz',r['monitor'])
        if i:check(f/'inertial.npz',rec['digest'])
        j=read(f/'result.json')
        assert r['trace']==j['npz'] and key(j)==key(r)
        target=groups[i,trial,r['variant']]
        assert key(r) not in target
        target[key(r)]=pair(f,j)
        counts[i]+=1
print('verified',counts, 'distinct trace hashes',len({h(t/'trace.npz') for g in groups.values() for t in g.values()}))
assert counts=={0:184,1:44,2:66}
def distinct():
    plants=set()
    zips=set()
    lengths=collections.Counter()
    for g in groups.values():
        for t in g.values():
            d=trace(t)
            assert d['plant'].shape==(len(d['command']),45)
            assert d['mit'].shape==(len(d['command']),16,6)
            lengths[len(d)]+=1
            plants.add(hashlib.sha256(d['plant'].tobytes()).hexdigest())
            zips.add(tuple((n,d[n].shape,d[n].dtype.str,hashlib.sha256(d[n].tobytes()).digest()) for n in sorted(d)))
    print('trace count by array count',lengths,'distinct array sets',len(zips),'distinct full plant sequences',len(plants))
distinct()
for root in old,old/'新图':
    for r in read(root/'运行.json'):
        if r['rule']=='ramp' and r['case']=='normal' and key(r) in groups[0,'normal','guard']:
            target=groups[-1,'normal','ramp']
            assert key(r) not in target
            target[key(r)]=pair(root/r['surface']/'ramp'/r['folder'],r)
def compare(a,b):
    u,v=groups[a],groups[b]
    keys=sorted(u.keys() & v.keys())
    c=collections.Counter()
    issues=[]
    for k in keys:
        x,y=trace(u[k]),trace(v[k])
        assert x.keys()==y.keys()
        diff=[n for n in x if not same(x[n],y[n])]
        c['arrays']+=len(x)
        c['match']+=len(x)-len(diff)
        c['zip']+=h(u[k]/'trace.npz')==h(v[k]/'trace.npz')
        c['review']+=h(u[k]/'review.json')==h(v[k]/'review.json')
        if diff:issues.append((k,diff))
    print('FULL',a,b,len(keys),'unpaired',len(u)-len(keys),len(v)-len(keys),dict(c),'bad',len(issues),issues[:3])
compare((-1,'normal','ramp'),(0,'normal','guard'))
compare((0,'normal','guard'),(0,'normal','bounded'))
for i,j in itertools.combinations(range(3),2):
    compare((i,'normal','bounded'),(j,'normal','bounded'))
def first(x,y):
    n=min(len(x),len(y))
    xx=x[:n].copy(order='C').view('u1').reshape(n,-1)
    yy=y[:n].copy(order='C').view('u1').reshape(n,-1)
    idx=np.flatnonzero(np.any(xx!=yy,axis=1))
    return int(idx[0]) if len(idx) else n
def event(t):
    return {e['ms']:tuple(e[q] for q in ('status','reason','permit','local_fault','index','complete')) for e in read(t/'review.json')['events']}
def prefix(u,v,k):
    x,y=trace(u),trace(v)
    n=min(len(x['plant']),len(y['plant']))
    a,b=event(u),event(v)
    t=min([ms//20 for ms in a.keys()|b.keys() if a.get(ms)!=b.get(ms)]+[n])
    for d in x,y:
        assert np.array_equal(d['observations'][:,0],np.arange(len(d['plant']))*20)
        assert len(d['forces'])==160+len(d['plant'])
    obs=first(x['observations'],y['observations'])
    stop=min(t,obs,first(x['command'],y['command']),first(x['requested'],y['requested']))
    assert stop>0
    diff=[]
    for name in ('warm','axis','plant','command','requested','mit','torques','forces'):
        limit=None if name in ('warm','axis') else stop+160*(name=='forces')
        if not same(x[name][:limit],y[name][:limit]):diff.append(name)
    for ext,cols in [('hold',('mu','x','peak_xy','peak_spin','max_tilt')),('async',('gyro',))]:
        p,q=[arrays(f.parent/(ext+'.npz')) for f in (u,v)]
        for name in cols:
            assert len(p[name])==160+len(x['plant']) and len(q[name])==160+len(y['plant'])
            if not same(p[name][:stop+160],q[name][:stop+160]):diff.append(ext+'.'+name)
    assert not diff,('ERROR physical mismatch',k,diff)
    print('-',' '.join(k), 'first event/obs/plant,end [ms] (end if none)', t*20,obs*20,first(x['plant'],y['plant'])*20,n*20,'prefix steps',stop,'diff',diff)
    return stop
compare((0,'common','bounded'),(1,'common','bounded'))
compare((0,'common','bounded'),(2,'common','bounded'))
for trial in ('common','common_slow'):
    compare((1,trial,'bounded'),(2,trial,'bounded'))
    for i,j in ([(0,1),(0,2),(1,2)] if trial=='common' else [(1,2)]):
        u,v=groups[i,trial,'bounded'],groups[j,trial,'bounded']
        print('PREFIX',trial,i,j)
        print('total comparable frames',sum(prefix(u[k],v[k],k) for k in sorted(u.keys() & v.keys())))


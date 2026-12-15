"""Contact-only identification on measured MIT and whole-body integration. Offline."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys,json
import numpy as np
from s2r_contact import tune,body
from s2r_recheck.support import sha,write,require,st
from s2r_recheck.rotate import csv_out

TRAIN=('D1L','D1R','CL2','CR1')
CHECK=('D2L','D2R','CL3','CR2')
DEFAULT=(.7,.005,.90,100.,0.,0.)
W=(1.,.015,.05,.45,5.5)
NAMES=('mu','solref_s','solimp0','impratio','rolling_m','spin_m')
BOUNDS=((.3,.5,.7,.9),(.003,.005,.009,.015),(.55,.75,.9),(1.,3.,10.,100.),
        (0.,.001,.003,.006),(0.,.005,.015))
REF='9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6'


def apply(m,p):
    mu,sec,imp,ratio,roll,spin=p
    require(.2<=mu<=1. and .002<=sec<=.02 and .3<=imp<=.95 and 1<=ratio<=100 and 0<=roll<=.01
            and 0<=spin<=.025 and m.npair==0 and m.geom(0).name=='floor' and m.opt.cone==1,'unsupported')
    if tuple(p)==DEFAULT:return
    m.opt.impratio=ratio
    for leg in ('FL','RL','FR','RR'):
        g=m.geom(leg+'_foot_0')
        require(g.contype[0]==1 and g.priority[0]==0,'wrong layer')
        g.priority[0]=1
        g.condim[0]=6 if roll>0 else 4 if spin>0 else 3
        g.friction[:]=[mu,spin,roll]
        g.solref[:]=[sec,1.]
        g.solimp[:2]=[imp,.95]


def plant(w,p,legs=tune.BASE):
    bot,par=tune.make(w,legs)
    require(bot.sources['urdf_sha256']==REF,'robot')
    apply(bot.model,p)
    return bot,par


def loss(r):
    return sum((r[k]/v)**2 for k,v in zip(('speed','position','worst_leg','worst_wheel','gyro','tilt','peak','yaw'),
             (.15,.02,.02,.15,.05,1.,3.,3.)))


def rank(rows):
    require(set(rows)==set(TRAIN),'training restriction')
    values=np.array([rows[k] for k in TRAIN])
    require(np.isfinite(values).all() and values.min()>0,'invalid metrics')
    q=values[:,0]/values[:,1]
    return float(q.max()),float(q.mean())


def vary(p):
    return [(*p[:i],v,*p[i+1:]) for i,vs in enumerate(BOUNDS) for v in vs]


@lru_cache(maxsize=10)
def cached(src,k):return body.load(src,k)


def windows(x,stride=1):
    t=x['t']
    return body.epochs(t,t[0],t[-1],100)[::stride]


def sample(job):
    src,n,w,p,stride,dest,tag=job
    require(dest is not None or n in TRAIN,'not training data')
    x=cached(src,n)
    bot,par=plant(w,p)
    si=windows(x,stride)
    v=body.join([body.segment(bot,par,x,i,100,False,dest is not None) for i in si])
    r=dict(source=n,tag=tag,windows=len(si),**body.summary(v))
    if dest:
        if tag in ('wheel','sr9'):
            prior=src.parent/'短程对照'/(n+'_zero_'+('fit1' if tag=='wheel' else 'stock')+'.npz')
            with np.load(prior) as ch:
                for k,z in v.items():np.testing.assert_array_equal(ch[k],z)
        path=dest/(n+'_'+tag+'.npz')
        with path.open('xb') as f:np.savez_compressed(f,**v)
        r.update(file=path.name,sha256=sha(path),peak_load=float(v['normal'].max()))
    return r


def evaluate(pool,src,ps,stride,origin=None):
    tasks=[(src,n,W,p,stride,None,'train') for p in ps for n in TRAIN]
    rows=list(pool.map(sample,tasks))
    base=origin or {v['source']:loss(v) for v in rows[:4]}
    if not origin:require(ps[0]==DEFAULT,'base')
    result=[]
    for i,p in enumerate(ps):
        sub=rows[4*i:4*i+4]
        r=rank({v['source']:(loss(v),base[v['source']]) for v in sub})
        result.append(dict(p=p,score=r,runs=sub))
    return result,base


def metrics(dest,rows):
    axes=[]
    for r in rows:
        path=dest/r['file']
        require(sha(path)==r['sha256'],'trace')
        with np.load(path) as d:
            delta=d['q_or_v_error'].reshape(-1,100,16)
            for end in [10,25,50,100]:
                a=(np.mean(delta[:,:end]**2,axis=(0,1)))**.5
                for n,e in zip(st.dyn.JOINTS,a):
                    bound=.15 if n.endswith('_foot_joint') else .02
                    axes.append(dict(source=r['source'],tag=r['tag'],samples=end,joint=n,rmse=e,limit=bound,ok=int(e<=bound)))
    csv_out(dest/'逐轴.csv',axes)


def run(src,fit,dest):
    dest.mkdir()
    require(tuple(json.loads(fit.read_text())['wheel'])==W,'upstream')
    rng=np.random.default_rng(839)
    candidates=sorted(set(vary(DEFAULT)+[tuple(float(rng.choice(x)) for x in BOUNDS) for _ in range(68)])-{DEFAULT})
    candidates.insert(0,DEFAULT)
    write(dest/'design.json',dict(axes=NAMES,choices=BOUNDS,base=DEFAULT,wheel=W,script=sha(Path(__file__)),
        seed=839,initial=candidates,stages='stride 4 random and one factor, neighbours of top 2, full training top 8 and controls',
        field='200 ms, ratios worst then mean',fit=TRAIN,checks=CHECK,input_sha=sha(src/'inputs.json'),
        upstream=sha(fit),urdf=REF))
    key=lambda x:(x['score'],x['p'])
    with ProcessPoolExecutor(max_workers=7) as pool:
        rows,base=evaluate(pool,src,candidates,4)
        win=sorted(rows,key=key)
        print('coarse',len(rows),win[0]['p'],win[0]['score'],flush=True)
        new=sorted(set(vary(win[0]['p'])+vary(win[1]['p']))-set(candidates))
        more,_=evaluate(pool,src,new,4,base)
        ranked=sorted(rows+more,key=key)
        short=sorted(set([v['p'] for v in ranked[:8]]+vary(DEFAULT))-{DEFAULT})
        final,_=evaluate(pool,src,[DEFAULT,*short],1)
        validated=sorted(final,key=key)
        write(dest/'search.json',dict(coarse=ranked,final=validated))
        best=validated[0]['p']
        ablations={'drop_'+k:(*best[:i],DEFAULT[i],*best[i+1:]) for i,k in enumerate(NAMES) if best[i]!=DEFAULT[i]}
        specs=dict(sr9=([1.,0.,1.,0.,0.],DEFAULT),wheel=(W,DEFAULT),contact=(W,best),
                   **{k:(W,p) for k,p in ablations.items()})
        write(dest/'frozen.json',dict(n=len(ranked),full=len(validated),top=best,ratio=validated[0]['score'],
             models=specs,sha=sha(dest/'search.json')))
        params=json.loads((dest/'frozen.json').read_text())['models']
        print('frozen',best,validated[0]['score'],flush=True)
        rows=list(pool.map(sample,[(src,n,w,p,1,dest,k) for k,(w,p) in params.items() for n in TRAIN+CHECK]))
    csv_out(dest/'逐段.csv',rows)
    metrics(dest,rows)
    for r in rows:
        if r['tag'] in ('wheel','contact'):print(r['tag'],r['source'],r['passed'],*[round(r[k],4) for k in
             ('speed','position','gyro','tilt','yaw','peak_load')])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))

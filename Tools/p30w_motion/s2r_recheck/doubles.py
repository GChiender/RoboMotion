"""Continuous legacy A-pairs. Never bridge the outage between A1 and A2."""
import sys,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import support as s,axle,resist
from .support import require,sha,write,st,MS

MODELS=('sr9','lag6','width','best','front')
JOBS=((0,),(1,),(2,),(3,),(0,1),(2,3))
ORIG='5f8fa3739b2ce7965c5d58d29752b9a4d69fe9545c8fdc2a50a2f7485f1faa6d'


def stitch(t,tt,u,v):
    i=int(t.searchsorted(tt[0]))
    n=len(t)-i
    require(len(u)==len(v) and len(u)>1 and 0<n<len(tt) and i>0 and np.all(t[i:]==tt[:n])
        and np.all(np.diff(t)>0) and np.all(np.diff(tt)>0),'seam')
    for x,y in zip(u,v):
        require(len(x)==len(t) and len(y)==len(tt) and np.array_equal(x[i:],y[:n]),'different overlap')
    return n,[np.concatenate([x[:i],y]) for x,y in zip(u,v)]


def phases(q,i):
    require(len(q)==4 and np.all(np.diff(q)>0),'edges')
    return [(f'A{i}_'+k,int(a),int(b)) for k,a,b in zip(('rise','hold','sit','release'),q,(*q[1:],q[-1]+300*MS))]


def data(src,d):
    w,spans,urdf=st.read_case(src/'跨场原片','A0')
    m=json.loads((d/'A.json').read_text())
    spec=json.loads((src/'跨场原片/sessions.json').read_text())
    require(sha(d/'A.npz')==m['native_sha256']==ORIG and m['urdf_sha256']==urdf
            and m['capture_id']==spec['cases']['A0']['capture_id'],'wrong input')
    with np.load(d/'A.npz') as z:old=dict(z)
    linked={}
    for k in ('joint_names','target_fields','imu_fields'):require(np.array_equal(w[k],old[k]),'field order')
    for stream,fields in [('state',['send_ns','mono_ns',*['q','dq','tau',*st.STATUS[3:]]]),
          ('imu',['raw_imu_send_ns','raw_imu_mono_ns','raw_imu']),
          ('target',['raw_target_send_ns','raw_target_mono_ns','raw_target'])]:
        count,arr=stitch(w[fields[0]],old[fields[0]],[w[k] for k in fields],[old[k] for k in fields])
        w.update(zip(fields,arr))
        linked[stream]=count
    start=[spans[0][1],*m['anchors']]
    events=[phases(st.boundaries(w['raw_target_send_ns'],w['raw_target'],a),i) for i,a in enumerate(start)]
    require([x[1:] for x in events[0]]==[x[1:] for x in spans],'A0 anchors')
    return w,linked,events


def model(key,p):
    c,bots=st._load(st.SOURCE)
    bot=bots['ref_j']
    v=c['effective_parameters']
    if key=='sr9':return bot,v
    bot=s.onset.change(bot,(.002,.89))
    v=s.lag.config(v,6)
    if key=='lag6':return bot,v
    if key=='width':return s.modify(bot,resist.WHEEL),v
    require(key in ('best','front'),'unknown')
    return axle.front(bot,v,tuple(p))


def one(args):
    src,d,out,indices,key,p=args
    w,_,events=data(src,d)
    phases=[r for i in indices for r in events[i]]
    obs,short,proof=st.prepare(w,phases)
    hist=st.dyn.inputs(dict(w,t0_ns=short[0],t1_ns=short[1]),history_ns=12*MS)
    st.check_heart(w['raw_target'][hist[7]:hist[7]+len(hist[3]),:,6])
    proof['extended_sha256']=hashlib.sha256(hist[3].tobytes()+hist[4].tobytes()).hexdigest()
    bot,par=model(key,p)
    sim,depth=s.simulate(bot,hist,np.eye(3),par)
    scores,edges,v=st.score_one(w,phases,obs,hist,sim)
    if key=='sr9' and indices==(0,):
        with np.load(src/'原指令起坐/A0_ref_j.npz') as z:
            for k,x in v.items():np.testing.assert_array_equal(z[k],x)
    name='-'.join(f'A{i}' for i in indices)
    path=out/(name+'_'+key+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,**sim,cmd_board_ns=hist[3],command=hist[4],target_fields=st.dyn.TARGET_FIELDS,
                lag_ns=st.dyn.parameter_arrays(par)[0],depth_m=depth)
    row=dict(segment=name,model=key,proof=proof,depth_mm=float(1000*depth.max()),scores=scores,edges=edges,
        steps=len(depth),trace_sha256=sha(path))
    write(path.with_suffix('.json'),row)
    print(name,key,[(k,int(r['passed']),r['passed_axes']) for k,r in scores.items()],flush=True)
    return row


def run(src,d,out):
    w,linked,e=data(src,d)
    report=st.audit(w,e[0][0][1]-40*MS,e[-1][-1][2]-1)
    require(report['issues'],'check original outage')
    upstream=out.parent/'前髋分离/frozen.json'
    opt=json.loads(upstream.read_text())
    ps=dict(sr9=None,lag6=None,width=None,best=opt['best'],front=opt['diag'])
    for ids in JOBS:
        require(not st.audit(w,e[ids[0]][0][1]-40*MS,e[ids[-1]][-1][2]-1)['issues'],'split not continuous')
    out.mkdir()
    write(out/'plan.json',dict(upstream=sha(upstream),origin=ORIG,origin_meta=sha(d/'A.json'),code=sha(Path(__file__)),
        source=sha(src/'SHA256SUMS'),overlap=linked,whole=report,segments=JOBS,phases=e,models=ps))
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(one,[(src,d,out,ij,k,ps[k]) for ij in JOBS for k in MODELS]))
    for name in set(r['segment'] for r in rows):
        require(len({r['proof']['extended_sha256'] for r in rows if r['segment']==name})==1,'different commands')
    st.tables(out,rows)
    write(out/'summary.json',dict(rows=[{k:v for k,v in row.items() if k!='edges'} for row in rows]))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))

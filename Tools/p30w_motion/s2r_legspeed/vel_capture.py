"""Read native P30W feedback. B and C/D loaders are deliberately separate."""
from pathlib import Path
import numpy as np
from s2r_clock.edge import D as LONG,table,write,sha
from s2r_hipphase.source import read
from s2r_sweep.clock_math import jumps
from s2r_transfer.sessions import BASE,NAMES,SOURCES,SHA,URDF
from s2r_rebound.real_run import digest
from .vel_math import GRID,measured,predict
from .vel_hold import check,timeline,held,forecast,profile,lattice,runs,MS,LEG,PREFIX

ROOT=Path(__file__).resolve().parents[3]
HOME=ROOT/'unit_tests/task_p30w_s2r_legspeed/velocity'
P=ROOT/'unit_tests/task_p30w_s2r_firstdiv/phase'
BASIS=P/'正式/时序.csv'
DSTART=ROOT/'unit_tests/task_p30w_s2r_floorframe/clock/正式/动作链.csv'
PIN={BASIS:'9c008351ab298f82e6d4245893fc50041bab00cf6865b98de0852ee5d1aba907',
    DSTART:'db41368e45dafd0343f0c4c924a9f4ac74c3d9cc7c8e5df3709c9a6697093ca9',
    P/'SHA256SUMS':'caa50729f5817c29fa0a3902b935c49f6abc8bb15e8864eaa9d7607148774e5e'}
TAGS=('leg','wheel')
BKEYS=['B0'+str(k) for k in range(1,6)]

def trim(t,x,mt,m,a,b):
    lo,hi=t.searchsorted([a,b])
    i,j=mt.searchsorted([a,b])
    check(0<i<j<len(mt) and mt[i]==a and mt[j]==b,'frame')
    timeline(mt[i-1:j+1])
    check((m[i:j,3::4,4]==3).all() and (m[[i-1,j],3::4,4]!=3).all(),'KD')
    timeline(t[lo:hi])
    check(t[lo]-a<=4*MS and b-t[hi-1]<=4*MS and np.isfinite(x[lo:hi]).all(),'feedback')
    return int(lo),int(hi)

def calibrated(rows):
    check(set(x['clip'] for x in rows)==set(BKEYS),'isolation')
    result={}
    for group in TAGS:
        items=[x for x in rows if x['group']==group and x['mode']=='board' and x['window']==20 and
               x['selection']=='clean' and x['status']=='ok']
        keys=sorted(set(x['clip'] for x in items))
        check(len(keys)>=3,'support')
        fields={}
        for f in ('s','tau_ms','unit_ms','delay_ms'):
            vals=[np.median([x[f] for x in items if x['clip']==k]) for k in keys]
            fields[f]=float(np.median(vals))
        fields['delay_ms']=float(GRID[np.argmin(abs(GRID-fields['delay_ms']))])
        result[group]=dict(**fields,clips=keys,used=len(items))
    return result

def batches(label,pins):
    check(sha(URDF)==SHA and all(sha(f)==h for f,h in PIN.items()),'identity')
    pins[str(URDF.relative_to(BASE))]=SHA
    for k in label:
        session=BASE/'P30W_运动采集'/SOURCES[k][0]/'session.json'
        check(sha(session)==SOURCES[k][2][0],'session')
        pins[str(session.relative_to(BASE))]=sha(session)
    docs={r['clip']:r for r in read(BASIS)}
    if label=='B':
        from s2r_floorframe import clock_b
        r,spans=clock_b.lateral()
        pins.update({str(f.relative_to(BASE)):h for f,h in clock_b.PINS.items()})
        for key,_,_ in spans:
            yield key,'B',r,int(docs[key]['start']),int(docs[key]['stop'])
        return
    check(label=='CD','label')
    from s2r_station import lateral_run as lat
    from s2r_passage import ground_raw as g
    data,fp=lat.load()
    pins.update(fp)
    for row in read(lat.INDEX/'脉冲.csv'):
        key=row['clip']
        if key in lat.NAMES:
            r,_,_=lat.extract(data,row,dict(names=[],params=[]),2620)
            yield key,'C',r,int(docs[key]['start']),int(docs[key]['stop'])
    r=g.source('D')
    with np.load(g.PAD) as z:
        jt=z['state_board_ns']
        pos=r['send_ns'].searchsorted(jt)
        x=z['state']
        for j,f in enumerate(('q','dq')):np.testing.assert_array_equal(x[:,:,j],r[f][pos])
        r['state']=x
        r['send_ns']=jt
    for f in (g.PAD,g.D/'备份/全场母源.npz'):pins[str(f.relative_to(BASE))]=g.PINS[f]
    enters={k['event']:k for k in read(DSTART)}
    for key in LONG:
        yield key,'D',r,int(enters[key]['enter']),int(g.labels(r,key[:2])[key])

def fresh(r,a,b,name,stream,out):
    t,x=r['send_ns'],r['state']
    mt,m=r['raw_target_send_ns'],r['raw_target']
    check(list(r['joint_names'])==NAMES and x.shape==(len(t),16,8),'state fields')
    i,j=trim(t,x,mt,m,a,b)
    raw=x[i:j];clock=t[i:j]
    same=held(x[i-1:j])[1:]
    leg=same[:,LEG].all(1)
    wheel=same[:,~LEG].all(1)
    joint=leg&wheel
    edges,stops=runs(leg)
    row=dict(clip=name,batch=stream,start=a,stop=b,feedback=clock[0],last=clock[-1],packets=len(leg),
        min_dt=np.diff(clock).min(),max_dt=np.diff(clock).max(),board_hz=(len(leg)-1)*1e9/(clock[-1]-clock[0]),
        state_codes='|'.join(map(str,np.unique(raw[:,:,5]).astype(int))),err_nonzero=np.sum(raw[:,:,6]!=0),
        heart_n=len(np.unique(raw[:,:,7])),leg_same=leg.sum(),wheel_same=wheel.sum(),joint=joint.sum(),
        periods=len(edges),min_period=np.diff(edges).min() if len(edges)>1 else None,
        max_period=np.diff(edges).max() if len(edges)>1 else None,
        triples=np.sum(stops-edges==3),sequence=digest(clock,raw),prefix=digest(t[i-PREFIX:i],x[i-PREFIX:i]) if i>=PREFIX else None,
        mit_jumps=jumps(m[mt.searchsorted(a):mt.searchsorted(b)]))
    try:
        first,idx=forecast(t,x,i)
    except ValueError as ex:
        row['unknown']=str(ex)
    else:
        y=profile(len(leg),first)
        row.update(first=first,anchors='|'.join(str(int(t[k])) for k in idx),
                   predicted=y.sum(),false_hits=(y&~leg).sum(),miss=(~y&leg).sum(),match=(y&leg).sum())
    for p,s in zip(edges,stops):
        if p==0 or s>=len(raw):continue
        before=p-1
        k=mt.searchsorted(clock[p])-1
        q=raw[:,:,0];v=raw[:,:,1]
        span=(clock[s]-clock[before])/1e9
        vel=(v[s,LEG]+v[before,LEG])*.5
        delta=q[s,LEG]-q[before,LEG]
        duration=float(delta@vel/(vel@vel)*1e3) if np.linalg.norm(vel)>=.5 else None
        out['重复'].append(dict(clip=name,batch=stream,first=p,last=s-1,prev_ns=clock[before],start_ns=clock[p],
             last_ns=clock[s-1],next_ns=clock[s],held=s-p,old_ms=(clock[s-1]-clock[before])/MS,
             span_ms=span*1000,projected_ms=duration,mit_heart=int(m[k,0,6]),wheel_all=wheel[p:s].sum(),
             wheel_fresh=(~same[p:s,~LEG]).sum(),axes_after=(~same[s,LEG]).sum(),velocity_norm=np.linalg.norm(vel)))
    for k,axis in enumerate(NAMES):
        z=raw[:,k]
        v=dict(clip=name,batch=stream,axis=axis,packets=len(raw),same=same[:,k].sum(),
            equal_q=np.sum(np.diff(z[:,0])==0),equal_dq=np.sum(np.diff(z[:,1])==0),
            saturated=np.sum(abs(z[:,0])>=12.5-25/65536),
            max_q=max(abs(z[:,0])),max_dq=max(abs(z[:,1])),wrap=np.sum(abs(np.diff(z[:,0]))>np.pi))
        for j,field in enumerate(('q','v','eff')):
            try:n,d,h=lattice(z[:,j])
            except ValueError:
                n,d,h=len(np.unique(z[:,j])),None,None
                v[field+'_offgrid']=1
            v.update({field+'_n':n,field+'_min':d,field+'_gcd':h})
        out['码格'].append(v)
    out['状态'].append(row)
    print(name,row['packets'],row['leg_same'],row['triples'],row.get('first'),row.get('miss'),row.get('false_hits'),row.get('unknown'),flush=True)
    return clock,raw,same

def analyze(label,frozen=None):
    pins={};out={f:[] for f in ('状态','重复','码格','逐轴','剖面')}
    if frozen:out['迁移']=[]
    for name,stream,r,a,b in batches(label,pins):
        clock,x,same=fresh(r,a,b,name,stream,out)
        for mode in ('board','ordinal'):
            for k,_,w,tag,n,stats,curve,values in measured(clock,x[:,:,0],x[:,:,1],same,mode):
                group='leg' if LEG[k] else 'wheel'
                meta=dict(clip=name,batch=stream,axis=NAMES[k],group=group,mode=mode,window=w,selection=tag,windows=n)
                out['逐轴'].append(dict(**meta,**stats))
                if w==20 and tag=='clean' and mode=='board':
                    out['剖面'].extend(dict(clip=name,axis=NAMES[k],**c) for c in curve)
                if frozen and stats['n'] and mode=='board':
                    out['迁移'].append(dict(**meta,n=stats['n'],status=stats['status'],
                          **predict(*values[:3],frozen[group])))
    return pins,out

def save(dest,tag,pins,out,extra):
    for name,rows in out.items():
        table(dest/(tag+name+'.csv'),rows)
    write(dest/(tag+'来源.json'),dict(
      inputs=pins,dependencies={str(f.relative_to(ROOT)):sha(f) for f in [*PIN,HOME/'plan.md',HOME/'口径.md',
           *sorted(Path(__file__).parent.glob('vel_*.py'))]},
      rows={tag+k:len(v) for k,v in out.items()},**extra))

if __name__=='__main__':
    import sys
    tag,dest=sys.argv[1],Path(sys.argv[2])
    if tag=='B':
        pins,out=analyze('B')
        params=calibrated(out['逐轴'])
        dest.mkdir()
        write(dest/'冻结.json',params)
        print(params,sha(dest/'冻结.json'))
        save(dest,'B',pins,out,dict(frozen=sha(dest/'冻结.json')))
    else:
        import json
        check(tag=='CD' and len(sys.argv)==4 and sha(dest/'冻结.json')==sys.argv[3],'frozen B')
        params=json.loads((dest/'冻结.json').read_text())
        pins,out=analyze('CD',params)
        save(dest,'CD',pins,out,dict(frozen=sys.argv[3]))

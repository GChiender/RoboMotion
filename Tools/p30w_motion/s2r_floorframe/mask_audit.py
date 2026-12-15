"""Range/clear paired prefix audit. Do not propagate a changed control along an old trace."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
import numpy as np
from .mask_live import scan,evaluate,FRONT,frame
from .mask_model import parent,Body,PREV,require,sha,recover,factory
from .mask_loss import SETS,stress

def sample_index(control,sensors,t):
    i=int((t-control[0,0])//20)
    require(1<=i<len(control) and control[i,0]==sensors[i-1,0]==t,'time')
    return i,i-1

def visible_parts(model,ids,blocked):
    counted=Counter(model.labels[j] for j in ids[blocked])
    return {name:counted[name] for name in ('trunk','leg','wheel')}

def coverage(ideal,seen):
    require(not (seen&~ideal).any(),'occlusion created a return')
    return int(ideal.sum()),int(seen.sum()),int((ideal&~seen).sum())

def mount_return(model,pose,local,z,station,scene,boxes):
    mount=SETS[station]
    dist,ids=model.intersect(pose,z,mount)
    expected=scan(local,scene,scene['boxes'],z,mount)
    measured=scan(pose,scene,boxes,z,mount)
    clear=scan(pose,scene,scene['boxes'],z,mount)
    def get(d,body):
        return evaluate(d,expected,body,mount,.05,None)
    return dict(range=get(measured,dist),clear=get(clear,dist),
                ideal=get(measured,np.full(360,-1.)),on_box=(measured<clear-1e-10)&
                ~((dist>=0)&(dist<=measured+1e-10)),
                dist=dist,ids=ids,expected=expected,measured=measured,baseline=clear)

def count(site,kind,t,z,station,model,r):
    hit,quiet,ideal=r['range'],r['clear'],r['ideal']
    ns,seen,lost=coverage(ideal.short,hit.short)
    parts=visible_parts(model,r['ids'],hit.blocked)
    require(sum(parts.values())==hit.blocked.sum(),'parts')
    return dict(site=site,model=kind,ms=t,z=z,mount=station,
        masked=int(hit.blocked.sum()),front_blind=int((hit.blocked&FRONT).sum()),**parts,
        ideal_short=ns,short=seen,hidden_short=lost,ideal_alarm=int(ideal.alarm),
        alarm=int(hit.alarm),clear_alarm=int(quiet.alarm),strict=int(hit.strict),
        clear_strict=int(quiet.strict),nearest_self_m=float(r['dist'][r['dist']>=0].min(initial=10.)))

def beam_rows(site,t,z,station,all_results,models):
    r=all_results['proxy']
    for j in range(360):
        row=dict(site=site,ms=t,z=z,mount=station,deg=j,expected=round(r['expected'][j],6),
                 empty=round(r['baseline'][j],6),measured=round(r['measured'][j],6),
                 eligible=int(r['ideal'].short[j]))
        for name,model in models.items():
            a=all_results[name]
            gid=int(a['ids'][j])
            row[name+'_part']=model.parts.get(gid,'-')
            row[name+'_geom']=gid
            row[name+'_self']=round(a['dist'][j],6)
            row[name+'_mask']=int(a['range'].blocked[j])
            row[name+'_short']=int(a['range'].short[j])
        yield row

def fetch(arm,ref):
    folder=PREV/'低障'/arm/'normal'/(ref['site']+'_stable')
    for name,key in [('trace.npz','trace'),('log.json','log'),('sign.npz','rgb'),('receipts.json','receipt')]:
        require(sha(folder/name)==ref[key],'source mismatch '+name)
    doc=json.loads((folder/'log.json').read_text())
    require(doc['site']==ref['site'] and doc['offline'] and not doc['hardware'] and doc['outcome']==ref['outcome'],'mission')
    with np.load(folder/'trace.npz',allow_pickle=False) as store:
        state,control,sensors=[store[k] for k in ('state','control','sensors')]
    require(state.shape==(len(control)+1,46) and np.isfinite(state).all() and
            (np.diff(control[:,0])==20).all() and np.array_equal(control[:,0]+20,sensors[:,0]),'alignment')
    return state,control,sensors

def work(payload):
    from s2r_jointloop.mission import setup
    first=payload[0]
    w,_=setup(dict(first[1],id=first[0]),'flat','fit1')
    proxy=Body(w.model)
    mesh=Body(factory())
    models=dict(proxy=proxy,mesh=mesh)
    require((len(proxy.parts),len(mesh.parts))==(35,17),'model coverage')
    require(all(proxy.m.joint(i).name==mesh.m.joint(i).name for i in range(17)),'joint names')
    origins=[];counts=[];beams=[];losses=[];history=[]
    for site,scene,extra,ref,base,e in payload:
        old_cap=int(e['capture_ms'])
        solid=int(e['solid_ms'])
        cap=(solid+99)//100*100
        require(old_cap>=cap and old_cap%100==0 and int(e['stop_ms'])==old_cap+40,'timing')
        boxes=scene['boxes']+[[*b[:4],.20] for b in extra]
        state,control,sensors=fetch('range',ref)
        empty,nominal,ss=fetch('clear',base)
        i,_=sample_index(control,sensors,old_cap+40)
        require(np.array_equal(state[:i+1],empty[:i+1]) and
            np.array_equal(control[:i],nominal[:i]) and np.array_equal(sensors[:i-1],ss[:i-1]),'prefix')
        gap=0.
        scalar_err=0.
        for t in range(cap-1000,cap+1,100):
            i,j=sample_index(control,sensors,t)
            raw=state[i]
            pose=raw[[0,1,-1]]
            local=sensors[j,1:4]
            proxy.set(recover(raw,w.qi))
            gap=max(gap,mesh.align(proxy))
            require((t>=solid)==(t==cap),'exposure')
            for z in (.12,.45):
                all_results={name:{} for name in models}
                for station in (SETS if t==cap else ('C','F')):
                    rays={}
                    for kind,model in models.items():
                        r=mount_return(model,pose,local,z,station,scene,boxes if t==cap else scene['boxes'])
                        rays[kind]=r
                        all_results[kind][station]=r
                        item=count(site,kind,t,z,station,model,r)
                        if station in ('C','F'):history.append(item)
                        if station=='C' and z==.12:
                            require(item['ideal_alarm']==int(t==old_cap),'original decision')
                        if t!=cap:continue
                        counts.append(item)
                        if station in ('C','F'):
                            ref_dist=model.scalar(pose,z,SETS[station])
                            scalar_err=max(scalar_err,float(np.max(abs(ref_dist-r['dist']))))
                            require(scalar_err<1e-8,'ray consistency')
                    if t==cap and station in ('C','F'):
                        beams.extend(beam_rows(site,t,z,station,rays,models))
                        if station=='F':
                            w.data.qpos[:]=proxy.d.qpos
                            expected=rays['proxy']['range']
                            old=w.data.qpos.copy()
                            check=frame(w,pose,local,scene,boxes,z=z)
                            require(check.alarm==expected.alarm and check.blind==expected.blind
                                    and np.array_equal(check.blocked,expected.blocked)
                                    and np.array_equal(check.short,expected.short) and
                                    np.array_equal(old,w.data.qpos),'frame interface')
                if t==cap and z==.12:
                    for kind,r in all_results.items():losses.extend(stress(site,kind,r))
        origins.append(dict(site=site,solid_ms=solid,capture_ms=cap,reference_capture_ms=old_cap,reference_stop_ms=old_cap+40,reference=ref['trace'],
                empty=base['trace'],prefix_states=(old_cap+40+3200)//20+1,pose_error=gap,ray_error=scalar_err))
    return origins,counts,beams,losses,history

def inputs():
    from s2r_contactbias.range_run import pairs
    rows,events=parent()
    refs={(r['site'],r['case']):r for r in rows}
    rec={r['site']:r for r in events}
    out=[]
    for e,row in pairs():
        if e['case']!='range':continue
        site,_,_,_,(_,scene,cfg),_=row
        out.append((site,scene,cfg['detour']['extra'],refs[site,'range'],refs[site,'clear'],rec[site]))
    require(len(out)==len(rec)==34 and len(refs)==68,'sources')
    return out

def run(n=3):
    require(1<=n<=6,'workers')
    tasks=inputs()
    with ProcessPoolExecutor(n) as pool:
        batches=list(pool.map(work,[tasks[k::n] for k in range(n)]))
    return tuple(sorted([row for b in batches for row in b[i]],key=lambda r:r['site']) for i in range(5))

def candidates(beams,site,mount,model):
    return {r['deg']:r[model+'_part'] if r[model+'_mask'] else '-' for r in beams
            if r['site']==site and r['mount']==mount and r['z']==.12 and r['eligible']}

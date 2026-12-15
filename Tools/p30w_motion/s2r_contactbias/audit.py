"""Read-back of simulation, event grants and same-prefix counterfactual clearance."""
from .patrol import *
from s2r_wheelphase.source import OLD as BASE
from s2r_mapshift import proof
from s2r_obstruction.clear import audit
from s2r_mapshift.score import evidence
def vanish(v,w,n):
    v,w=np.asarray(v),np.asarray(w)
    if (v.shape!=w.shape or v.ndim!=1 or n<1 or not np.isfinite(v+w).all()):raise ValueError('not paired')
    if len(v)<n:return None
    ok=(abs(v)<=.01)&(abs(w)<=.05)
    hit=np.flatnonzero(np.convolve(ok,np.ones(n,dtype=int),'valid')==n)
    return int(hit[0]+n-1) if len(hit) else None
def landed(v):
    i=np.flatnonzero((v==0).all(1))
    if not len(i) or v[i[0]:].any():raise ValueError('zero lost')
    return int(i[0])
def folder_for(root,e):
    return root/e['case']/'normal'/(e['site']+'_stable')
def check_row(args):
    base,pair=args
    e,r=pair
    site,_,_,_,entry,_=r
    folder=folder_for(base,e)
    orig=BASE/'巡检/normal'/(site+'_stable')
    require(sha(orig/'trace.npz')==e['trace_sha'],'prior')
    d=json.loads((folder/'log.json').read_text())
    require(d['hardware']==False and d['offline'] and d['outcome']=='no_anchor' and d['site']==site,'not stopped')
    start,request,first=map(int,(e['solid_ms'],e['stop_ms'],e['onset_ms']))
    i=(request+3200)//20
    with np.load(folder/'trace.npz') as z:
        raw,c,m,s=(z[n] for n in ('state','control','mit','sensors'))
    require(raw.shape==(len(c)+1,46) and m.shape==(len(c),16,6) and np.isfinite(m).all() and np.isfinite(raw).all(),'plant')
    with np.load(orig/'trace.npz') as old:
        x=old['state']
        for prev,now,n in [(x,raw,i+1),(old['mit'],m,i),(old['control'],c,i),(old['sensors'],s,i-1)]:
            require(np.array_equal(prev[:n],now[:n]),'nonidentical prefix '+site+' '+e['case'])
    require(d['stop']['reason']==trigger(request,e) and d['stop']['request']==request and not d['changes'],'event')
    require(d['events'][-1]['status']=='CANCELLED' and not any(r['status']=='ACCEPTED' and r['ms']>=request for r in d['events']),'re-grant')
    permit=proof.authorize(d['events'],c,s)
    brake=proof.brake(dict(d,trigger=start),raw,c,s)
    require((s[i-1:,6]==1).all() and brake['resume_ms']==-1 and brake['end_stable']==1 and d['settled'],'release')
    require(landed(c[i:,2:5])*20==brake['zero_ms'],'zero time')
    v=np.linalg.norm(raw[:,7:9],axis=1)
    # 26 endpoint samples cover 25 intervals = 500 ms.
    at=vanish(v[i:],raw[i:,12],26)
    require(at is not None,'rest')
    last=np.flatnonzero((v[i:]>.01)|(abs(raw[i:,12])>.05))
    stable=(int(last[-1])+1 if len(last) else 0)+25
    require(i+stable<len(raw),'no terminal confirmation')
    extra=entry[2]['detour']['extra'];scene=entry[1]
    path=raw[:,[0,1,-1]]
    now=audit(scene,extra,path,(start+3200)//20)
    then=audit(scene,extra,x[:,[0,1,-1]],(start+3200)//20)
    frames=evidence(d,folder,path,scene,extra)
    require(len(frames)==1 and frames[0]['decision']=='go' and all(sha(folder/v)==sha(orig/v) for v in ['sign.npz','receipts.json']),'image or mission')
    delta=raw[i:,:2]-raw[i,:2]
    movement=1000*np.linalg.norm(delta,axis=1)
    require(brake.pop('reason')==e['reason'],'mismatch')
    rec=dict(**e,elapsed_ms=d['ms'],active=int(np.any(c[i-1,2:5])),prefix=i,authorized=permit,action=d['stop']['action'],
       delay_ms=request-first,world_ms=request-start,**brake,confirm_ms=20*at,final_ms=20*stable,
       return_ms=20*(stable-at),end_mm=float(movement[-1]),peak_mm=movement.max(),
       min_m=now['lower_m'],safe=int(now['safe']),contact=int(now['contact']),base_min=then['lower_m'],base_contact=int(then['contact']),
       trace=sha(folder/'trace.npz'),log=sha(folder/'log.json'),rgb=sha(folder/'sign.npz'),receipt=sha(folder/'receipts.json'))
    samples=[]
    for j in range(i-2,len(c)):
        samples.append(dict(site=site,case=e['case'],ms=(j-i)*20,ref=np.linalg.norm(c[j,5:7]),cmd=np.linalg.norm(c[j,2:4]),
             yaw=c[j,4],speed=v[j],spin=raw[j,12],x=raw[j,0],y=raw[j,1],heading=raw[j,-1],
             mm=1000*np.linalg.norm(raw[j,:2]-raw[i,:2]),blocked=int(s[j-1,6]),wheel=np.max(abs(raw[j,41:45]))))
    return rec,samples
def run(folder,out,n):
    require(stamp()==json.loads((folder/'计划.json').read_text()),'manifest')
    with ProcessPoolExecutor(n) as pool:res=list(pool.map(check_row,[(folder,p) for p in tasks()]))
    out.mkdir()
    rows=[r for r,s in res]
    dump(out/'工单.csv',rows);dump(out/'运动.csv',[x for r,s in res for x in s])
    groups=[]
    for case in CASES:
        cells=[r for r in rows if r['case']==case]
        for field in ['v0','delay_ms','hold_ms','zero_ms','measured_ms','confirm_ms','final_ms','peak_mm','end_mm','min_m']:
            v=np.array([r[field] for r in cells])
            groups.append(dict(case=case,field=field,n=len(v),minimum=v.min(),median=np.median(v),p95=np.percentile(v,95),
               maximum=v.max(),worst=cells[int(np.argmin(v) if field=='min_m' else np.argmax(v))]['site']))
        print(case,len(cells),sum(x['active'] for x in cells),sum(x['safe'] for x in cells),
            sum(x['base_contact'] for x in cells),min(x['min_m'] for x in cells),max(x['peak_mm'] for x in cells))
    dump(out/'分组.csv',groups)
if __name__=='__main__':run(HERE/'停车',Path(sys.argv[1]),int(sys.argv[2]))

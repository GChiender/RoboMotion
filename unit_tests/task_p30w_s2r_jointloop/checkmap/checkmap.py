"""Independent swept-circle check on archival 20 ms polylines. Imports no task code."""
import ast,csv,math,json,hashlib,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2]
SRC=BASE/'Tools/p30w_motion'
SOURCES=['patrol30/scenes.py','patrol30/extra.py','s2r_rgb/unseen.py','s2r_traction/halls.py']
R=.586


def need(check,why):
    if not check:raise ValueError(why)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def maps():
    rooms={}
    for fn,first in zip(SOURCES,(1,31,37,43)):
        tree=ast.parse((SRC/fn).read_text())
        name='_LAYOUTS' if first==1 else 'plans'
        block=tree if first==1 else next(node for node in tree.body if isinstance(node,ast.FunctionDef)
                  and node.name=={31:'extra',37:'unseen',43:'layouts'}[first])
        values=ast.literal_eval(next(n.value for n in block.body if isinstance(n,ast.Assign)
                        and isinstance(n.targets[0],ast.Name) and n.targets[0].id==name))
        for i,(_,label,_,size,start,points,boxes) in enumerate(values,first):
            rooms[f'P{i:02}']=dict(label=label,size=list(size),start=list(start),points=list(map(list,points)),
                                   boxes=list(map(list,boxes)))
    need(set(rooms)=={f'P{i:02}' for i in range(1,49)},'map id')
    return rooms


def foot(a,b):
    v=b-a
    sq=(v*v).sum(axis=1)
    f=np.clip(np.divide(-(a*v).sum(axis=1),sq,out=np.zeros_like(sq),where=sq>0),0.,1.)
    p=a+f[:,None]*v
    return np.hypot(p[:,0],p[:,1]),f


def box(a,b,bounds):
    # Exact 2-D segment/rectangle separation. Closest pair includes an endpoint on
    # one of the two features unless the segment enters the rectangle.
    low=np.array(bounds[:2])
    high=np.array(bounds[2:4])
    def dist(p):
        gap=np.maximum(np.maximum(low-p,p-high),0.)
        return np.hypot(gap[:,0],gap[:,1])
    da,db=dist(a),dist(b)
    d,t=np.minimum(da,db),(db<da).astype(float)
    v=b-a
    with np.errstate(divide='ignore',invalid='ignore'):
        q=(low-a)/v
        r=(high-a)/v
    lower=np.where(v==0.,-np.inf,np.minimum(q,r)).max(axis=1)
    upper=np.where(v==0.,np.inf,np.maximum(q,r)).min(axis=1)
    hit=(np.maximum(lower,0.)<=np.minimum(upper,1.))&~np.any((v==0.)&((a<low)|(a>high)),axis=1)
    d[hit]=0.
    t[hit]=np.maximum(0.,lower[hit])
    for x in (low[0],high[0]):
        for y in (low[1],high[1]):
            p=np.array([x,y])
            proj,f=foot(a-p,b-p)
            yes=proj<d
            d[yes]=proj[yes];t[yes]=f[yes]
    return d,t


def nearest(xy,room):
    a=xy[:-1];b=xy[1:]
    w,h=room['size']
    walls=np.array([xy[:,0],w-xy[:,0],xy[:,1],h-xy[:,1]])
    k=walls.argmin(axis=0)
    u=walls.min(axis=0)
    last=u[1:]<u[:-1]
    d=np.minimum(u[:-1],u[1:])
    k=np.where(last,k[1:],k[:-1])
    t=last.astype(float)
    for j,bounds in enumerate(room['boxes'],4):
        v,f=box(a,b,bounds)
        yes=v<d
        d[yes]=v[yes];t[yes]=f[yes];k[yes]=j
    return d,t,k


def marker(path,origin,start):
    x,y,h=origin
    age=np.arange(0,2201,20)
    across=(age-1100)*.00085
    where=np.column_stack((x+1.16*math.cos(h)-across*math.sin(h),
                           y+1.16*math.sin(h)+across*math.cos(h)))
    rel=path[start//20:start//20+len(age)]-where
    d,t=foot(rel[:-1],rel[1:])
    i=int(d.argmin())
    return float(d[i]),float(start+(i+t[i])*20)


def reached(win,point,h):
    need(len(win)>=25 and np.isfinite(win[-25:]).all(),'missing pose')
    w,x,y,z=win[-1,3:7]
    yaw=math.atan2(2.*(w*z+x*y),w*w+x*x-y*y-z*z)
    err=math.dist(win[-1,:2],point)
    ang=abs(math.degrees(math.remainder(yaw-h,math.tau)))
    v=float(np.max(np.hypot(win[-25:,7],win[-25:,8])))
    g=float(np.max(np.abs(win[-25:,12])))
    return dict(err_mm=err*1000.,angle_deg=ang,speed_mm_s=v*1000.,spin=g,
                valid=bool(err<=.08 and ang<=5 and v<=.01 and g<=.05))


def analyze(job):
    base,group,folder,room=job
    path=base/group/folder
    meta=path/'review.json'
    raw=path/'trace.npz'
    data=json.loads(meta.read_text())
    need(data['name']==folder,'mismatched folder')
    prefix=dict(group=group,run=folder,layout=data['layout'],label=room['label'],
                terrain=data['terrain'],model=data['model'])
    with np.load(raw,allow_pickle=False) as pack:
        warm=pack['warm'];plant=pack['plant'][:,:13];obs=pack['observations'][:,:2]
        need(list(pack['columns'][:2])==['ms','step'],'schema')
    n=len(obs)
    need(len(warm)==160 and len(plant)==n and np.array_equal(obs[:,0],np.arange(n)*20),'time')
    state=np.vstack((warm,plant))
    need(np.isfinite(state).all(),'nonfinite')
    xy=state[:,:2].copy()
    d,t,k=nearest(xy,room)
    names=['left','right','bottom','top']+['box'+str(i+1) for i in range(len(room['boxes']))]
    distance=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    def metric(a,b):
        i=int(np.argmin(d[a:b]))+a
        q=xy[i]+t[i]*(xy[i+1]-xy[i])
        return dict(first_ms=int(20*(a-159)),end_ms=int(20*(b-159)),length_m=float(distance[a:b].sum()),
                   center_m=float(d[i]),gap_mm=float(1000.*(d[i]-R)),at_ms=float(20*(i-159+t[i])),
                   x_m=float(q[0]),y_m=float(q[1]),feature=names[k[i]],
                   overlap=int(d[i]<=R),center_in=int(d[i]<=0.),below_670=int(d[i]<.67))
    intervals=np.r_[0,np.flatnonzero(np.diff(obs[:,1]))+1,n].astype(int)
    tasks=data['tasks']
    pieces=[dict(**prefix,tag='warm',step=0,stage=0,**metric(0,159))]
    keys=[]
    goal_steps=[(i,item) for i,item in enumerate(tasks) if item[3]]+[(len(tasks)-1,tasks[-1])]
    need([item[0] for _,item in goal_steps]==[0,1,2,3],'station ordering')
    for j,(u,v) in enumerate(zip(intervals[:-1],intervals[1:])):
        idx=int(obs[u,1])
        need(idx==j and np.all(obs[u:v,1]==idx),'non-contiguous steps')
        g,pt,h,look=tasks[idx]
        pieces.append(dict(**prefix,tag='inspect' if look else 'walk',step=idx+1,stage=g+1,
                           **metric(u+159,v+159)))
    replies={r['index']:r for r in data['replies']}
    for stage,((idx,task),target) in enumerate(zip(goal_steps,room['points']+[room['start']]),1):
        need(math.dist(target,task[1])<1.e-8,'target mismatch')
        r=replies.get(idx)
        p=dict(**prefix,stage=stage,step=idx+1,goal_x=target[0],goal_y=target[1])
        if r:
            m=r['ms']
            need(m%20==0 and 0<m<=n*20 and obs[m//20-1,1]==idx,'receipt timing')
            s=state[:160+m//20]
            keys.append(dict(**p,ms=m,x_m=float(s[-1,0]),y_m=float(s[-1,1]),
                       accepted=int(r['accepted']),**reached(s,target,task[2])))
        else:
            keys.append(dict(**p,ms=None,x_m=None,y_m=None,accepted=0,err_mm=None,angle_deg=None,
                             speed_mm_s=None,spin=None,valid=False))
    info=metric(0,len(d))
    row=dict(**prefix,reason=data['reason'],samples=n,walk=sum(x['tag']=='walk' for x in pieces),
             inspections=sum(x['tag']=='inspect' for x in pieces),tasks=len(tasks),replies=len(replies),
             executed_steps=len(intervals)-1,points=sum(a['accepted'] and a['valid'] for a in keys[:3]),
             home=int(keys[-1]['accepted'] and keys[-1]['valid']),
             valid_all=int(all(a['accepted'] and a['valid'] for a in keys)),
             return_m=sum(a['length_m'] for a in pieces if a['stage']==4),**info)
    row['active_min_mm']=metric(159,len(d))['gap_mm']
    if data['start'] is not None:
        start=data['start']
        need(start%20==0 and start+2200<=n*20 and
          math.dist(data['origin'][:2],xy[159+start//20])<1.e-7,'marker')
        dist,stamp=marker(xy[159:],data['origin'],start)
        row.update(marker_center_m=dist,marker_ms=stamp,marker_gap_mm=1000.*(dist-R),
                   proxy_gap_mm=1000.*(dist-R-.24))
    else:row.update(marker_center_m=None,marker_ms=None,marker_gap_mm=None,proxy_gap_mm=None)
    row.update(trace=str(raw.relative_to(base)),trace_sha=sha(raw),review_sha=sha(meta))
    return row,pieces,keys


def stats(rows,pieces,keys):
    walk=[r for r in pieces if r['tag']=='walk']
    sent=[k for k in keys if k['ms'] is not None]
    active=[r for r in rows if r['marker_ms'] is not None]
    return dict(runs=len(rows),maps=len(set(r['layout'] for r in rows)),intervals=sum(r['samples']+159 for r in rows),
           warm_included=159*len(rows),metres=sum(r['length_m'] for r in rows),walks=len(walk),
           walk_overlap=sum(r['overlap'] for r in walk),walk_under_670=sum(r['below_670'] for r in walk),
           walks_center_in=sum(r['center_in'] for r in walk),
           any_overlap=sum(r['overlap'] for r in rows),any_under_670=sum(r['below_670'] for r in rows),
           min_walk=min(walk,key=lambda r:r['gap_mm']),min_gap=min(rows,key=lambda r:r['gap_mm']),
           marker_count=len(active),min_marker=min(active,key=lambda r:r['proxy_gap_mm']) if active else None,
           max_arrival=max(sent,key=lambda r:r['err_mm']) if sent else None,
           max_yaw=max(sent,key=lambda r:r['angle_deg']) if sent else None,
           accepted_points=sum(r['points'] for r in rows),returned=sum(r['home'] for r in rows),
           valid_runs=sum(r['valid_all'] for r in rows),replies=len(sent),
           return_length=sum(r['return_m'] for r in rows),return_walks=sum(r['stage']==4 for r in walk),
           return_worst=min((r for r in walk if r['stage']==4),key=lambda r:r['gap_mm'],default=None))


def write_csv(dest,rows):
    with dest.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run(base,folder,groups):
    rooms=maps()
    jobs=[];missing=[]
    for group in groups:
        cfg=json.loads((base/group/'design.json').read_text())
        for sid,terrain,model,mode,_ in cfg['tasks']:
            name='_'.join([sid,model,terrain,mode])
            if (base/group/name/'review.json').is_file() and (base/group/name/'trace.npz').is_file():
                jobs.append((base,group,name,rooms[sid]))
            else:missing.append([group,name])
    with ProcessPoolExecutor(max_workers=4) as pool:batches=list(pool.map(analyze,jobs))
    trials=[r for r,_,_ in batches]
    pieces=[r for _,p,_ in batches for r in p]
    keys=[r for _,_,k in batches for r in k]
    results={}
    for group in ['overall','clean','stress']:
        def use(r):return group=='overall' or (r['group']=='stress')==(group=='stress')
        subset=[r for r in trials if use(r)]
        if subset:results[group]=stats(subset,[r for r in pieces if use(r)],[r for r in keys if use(r)])
    out=HERE/folder
    out.mkdir()
    write_csv(out/'逐圈.csv',trials);write_csv(out/'逐段.csv',pieces);write_csv(out/'三点与返程.csv',keys)
    (out/'摘要.json').write_text(json.dumps(dict(stats=results,missing=missing,inputs={p:sha(SRC/p) for p in SOURCES},
             design={g:sha(base/g/'design.json') for g in groups},source=sha(Path(__file__))),
             ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (out/'地图.json').write_text(json.dumps(rooms,ensure_ascii=False,indent=2)+'\n')
    for group,result in results.items():
        print(group,{k:v for k,v in result.items() if not isinstance(v,dict)})
        for k in ('min_walk','min_marker','max_arrival','max_yaw'):
            r=result[k]
            if r:print(k,r['run'],r.get('step'),r.get({'min_walk':'gap_mm','min_marker':'proxy_gap_mm',
                                'max_arrival':'err_mm','max_yaw':'angle_deg'}[k]))
    print('missing',len(missing))


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],sys.argv[3:])

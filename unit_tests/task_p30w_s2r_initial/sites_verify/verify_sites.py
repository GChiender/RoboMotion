"""Read-only, controller-independent geometry and physical-trajectory audit."""
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,ast,csv,hashlib,json,math,struct
import numpy as np

HERE=Path(__file__).resolve().parent
SRC=HERE.parents[2]/'Tools/p30w_motion'
OLD=['patrol30/scenes.py','patrol30/extra.py','s2r_rgb/unseen.py','s2r_traction/halls.py']
SERIES=['异步联调01/扩展/main','异步联调01/main','新增巡检01/main']
MODELS=('sr9','fit1')
R=.586


def need(cond,why):
    if not cond:raise ValueError(why)


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):return json.loads(path.read_text())


def write(out,obj):
    with out.open('x') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.item())
        f.write('\n')


def sheet(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def geometry(size,boxes):
    def exact(z):
        a=np.array(z)*10
        need(np.allclose(a,a.round(),atol=1e-8,rtol=0),'geometry not on decimetre grid')
        return a.round().astype(int)
    width,height=exact(size)
    cells=np.zeros((height,width),bool)
    for item in boxes:
        a,b,c,d=exact(item[:4])
        need(0<=a<c<=width and 0<=b<d<=height and item[4]>0,'invalid obstacle')
        cells[b:d,a:c]=True
    variants=[]
    for order in range(4):
        turn=np.rot90(cells,order)
        for z in (turn,turn[:,::-1]):
            variants.append(struct.pack('>II',*z.shape)+np.packbits(z).tobytes())
    return hashlib.sha256(min(variants)).hexdigest(),int(cells.sum())/100


def maps(base,old_only):
    rooms={}
    for name,first,count in zip(OLD,(1,31,37,43),(30,6,6,6)):
        tree=ast.parse((SRC/name).read_text())
        data=next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n,ast.Assign)
                  and getattr(n.targets[0],'id','')==('_LAYOUTS' if first==1 else 'plans'))
        need(len(data)==count,'wrong layout count')
        for i,(f,l,c,s,h,p,b) in enumerate(data,first):
            rooms[f'P{i:02}']=dict(family=f,label=l,challenge=c,size=list(s),start=list(h),
                                          points=list(map(list,p)),boxes=list(map(list,b)))
    old=read(HERE.parents[1]/'task_p30w_s2r_jointloop/checkmap/full/地图.json')
    need(all({k:rooms[u][k] for k in old[u]}==old[u] for u in rooms),'map drift')
    if not old_only:
        new=read(base/'新增巡检01/地图.json')
        need(set(new)=={f'P{i}' for i in range(65,77)},'expected P65–76')
        rooms.update(new)
    seen={}
    for sid,z in rooms.items():
        need(len(z['points'])==3 and len(set(map(tuple,z['points']+[z['start']])))==4,'stations')
        k,square=geometry(z['size'],z['boxes'])
        z['hash']=k;z['duplicate']=seen.get(k,'');z['occupied_m2']=square
        seen.setdefault(k,sid)
    return rooms


def minima(path,room):
    """Exact minimum over linear intervals. Only examine segments whose Lipschitz
    lower bound can beat the nearest archived point; optimize piecewise quadratics."""
    need(len(path)>=2 and np.isfinite(path).all(),'bad trajectory')
    seg=np.diff(path,axis=0)
    length=np.hypot(*seg.T)
    wall=np.hstack((path,np.array(room['size'])-path))
    d=wall.min(1)
    index=wall.argmin(1)
    for k,b in enumerate(room['boxes'],4):
        gap=np.maximum(np.maximum(np.asarray(b[:2])-path,path-np.asarray(b[2:4])),0.)
        sep=np.hypot(*gap.T)
        index[sep<d]=k
        d=np.minimum(d,sep)
    lower=(d[1:]+d[:-1]-length)*.5
    j=int(d.argmin())
    best=d[j];xy=path[j];where=float(j);who=index[j]
    sl=np.flatnonzero(lower<best)
    if len(sl) and best>0.:
        x=path[sl];v=seg[sl]
        sq=(v*v).sum(1)
        for k,b in enumerate(room['boxes'],4):
            lo,hi=np.asarray(b[:2]),np.asarray(b[2:4])
            params=[]
            for corner in (lo,hi):
                # Boundary times cover closest points on flat sides and crossing.
                params.extend(np.divide(corner-x,v,out=np.zeros_like(v),where=v!=0).T)
            for X in (lo[0],hi[0]):
                for Y in (lo[1],hi[1]):
                    proj=((np.array([X,Y])-x)*v).sum(1)
                    params.append(np.divide(proj,sq,out=np.zeros_like(sq),where=sq>0))
            ratios=np.clip(np.stack(params),0.,1.)
            points=x[None,:,:]+ratios[:,:,None]*v[None,:,:]
            offsets=np.maximum(0,np.maximum(lo-points,points-hi))
            distances=np.hypot(offsets[:,:,0],offsets[:,:,1])
            a,h=np.unravel_index(distances.argmin(),distances.shape)
            if distances[a,h]<best:
                best=distances[a,h];xy=points[a,h];where=sl[h]+ratios[a,h];who=k
    need(min(lower)-1e-9<=best<=min(d)+1e-9,'invalid clearance bound')
    return dict(center_m=float(best),lower_m=float(min(lower)),sample_m=float(min(d)),
            gap_mm=float((best-R)*1000),x_m=float(xy[0]),y_m=float(xy[1]),position=float(where),
            length_m=float(length.sum()),feature=['西墙','南墙','东墙','北墙'][who] if who<4 else f'箱体{who-3}')


def receipt(state,target,bearing):
    need(len(state)>=25 and np.isfinite(state[-25:]).all(),'missing speed window')
    w,x,y,z=state[-1,3:7]
    need(abs(math.hypot(w,x,y,z)-1.)<1e-5,'quaternion')
    heading=math.atan2(2*(x*y+w*z),w*w+x*x-y*y-z*z)
    deg=abs(math.degrees(math.remainder(heading-bearing,math.tau)))
    mm=1000*math.dist(state[-1,:2],target)
    speed=1000*np.hypot(state[-25:,7],state[-25:,8]).max()
    spin=max(abs(state[-25:,12]))
    return dict(err_mm=mm,angle_deg=deg,speed_mm_s=float(speed),spin=float(spin),
                valid=bool(mm<=80 and deg<=5 and speed<=10 and spin<=.05))


def exposure(state,ms,signed,goal,bearing):
    need(0<=ms<=signed and ms%20==0 and len(state)>=160+ms//20,'站牌时刻错误')
    return receipt(state[:160+ms//20],goal,bearing)


def phase(r,valid):
    if r is None:return '缺回执'
    if not r['accepted']:return '未签收'
    return '通过' if valid else '真值未到'


def route_check(tasks,room):
    indices=[i for i,z in enumerate(tasks) if z[3]]+[len(tasks)-1]
    need([tasks[i][0] for i in indices]==[0,1,2,3],'station order')
    for idx,point in zip(indices,room['points']+[room['start']]):
        need(math.dist(tasks[idx][1],point)<1e-7,'target drift')
    return indices


def event_status(r,event):
    return bool(event and event['done'] and r['ms']==event['ms'] and r['id']==event['action_id']
        and event['requested']==r['index'] and event['status'] in ('STEP_DONE','COMPLETED'))


def marker(trace,meta):
    ms=meta['start']
    if ms is None or ms%20 or ms+2200>20*(len(trace)-1):return None
    path=trace[ms//20:ms//20+111]
    x,y,h=meta['origin']
    need(math.dist([x,y],path[0])<1e-7,'crossing origin')
    axis=np.array([math.cos(h),math.sin(h)])
    offset=np.array([-axis[1],axis[0]])
    rel=path-([x,y]+1.16*axis+.00085*(np.arange(111)*20-1100)[:,None]*offset)
    v=np.diff(rel,axis=0)
    dist=(v*v).sum(1)
    ft=np.clip(np.divide(-(v*rel[:-1]).sum(1),dist,out=np.zeros_like(dist),where=dist>0),0.,1.)
    return float((np.linalg.norm(rel[:-1]+v*ft[:,None],axis=1).min()-R-.24)*1000)


def inspect(root,folder,room,header,entry):
    folder=root/folder
    meta=folder/'review.json';trace=folder/'trace.npz'
    data=read(meta)
    need(entry and digest(meta)==entry['decision'] and digest(trace)==entry['npz'],'档案缺索引或散列不符')
    sid=header['id']
    need((data['name'],data['layout'],data['terrain'],data['model'],data['mode'])==
         (folder.name,sid,'flat',header['model'],'clean'),'元数据不符')
    keys=route_check(data['tasks'],room)
    with np.load(trace,allow_pickle=False) as z:
        need(list(z['columns'][:2])==['ms','step'],'时标列')
        warm=z['warm'];states=z['plant'][:,:13];obs=z['observations'][:,:2]
    n=len(states)
    need(len(warm)==160 and n==len(obs) and np.array_equal(obs[:,0],np.arange(n)*20),'时间不连续')
    state=np.vstack([warm,states])
    need(np.isfinite(state).all() and math.dist(warm[0,:2],room['start'])<.02,'真值或起点异常')
    path=state[:,:2]
    clearance=minima(path,room)
    clearance['at_ms']=20*(clearance.pop('position')-159)
    gap=marker(path[159:],data)
    flags=[]
    if room['duplicate']:flags.append('重复布局')
    if not data['events'] or not data['events'][-1]['complete'] or data['reason']!='complete':
        flags.append('运行中止 '+str(data['reason']))
    if data['fault'] or data['hit'] or data['unqualified'] or data['issue']:flags.append('故障或接触')
    if clearance['center_m']<.67:flags.append('静态余量不足')
    if gap is None or gap<=0:flags.append('横穿缺证或近距')
    events={r['ms']:r for r in data['events'] if r['done']}
    replies={r['index']:r for r in data['replies']}
    panels={v['station']:v for v in data['checks']}
    if len(replies)!=len(data['replies']) or len(data['checks'])!=3:flags.append('回执或站牌记录不全')
    if list(replies)!=list(range(len(data['tasks']))):flags.append('未按序签收')
    if len(set(x['id'] for x in data['replies']))!=len(replies):flags.append('重复签收')
    arrivals=[];intervals=[]
    for j,(g,pt,h,look) in enumerate(data['tasks']):
        stage=keys.index(j)+1 if j in keys else 0
        info=dict(**header,step=j+1,stage=stage,goal_x=pt[0],goal_y=pt[1],bearing=h)
        r=replies.get(j)
        if not r:
            arrivals.append(dict(**info,status='缺回执'))
            continue
        tm=r['ms']
        need(tm%20==0 and 0<tm<=20*n and int(obs[tm//20-1,1])==j,'回执与步号不符')
        k=159+tm//20
        m=receipt(state[:k+1],pt,h)
        result=phase(r,m['valid'])
        p=panels.get(g+1,{}) if look else {}
        if result=='通过' and not event_status(r,events.get(tm)):result='事件不符'
        reading=('alarm' if (int(sid[1:])+g)%4==0 else 'normal') if look else ''
        image='';photo={}
        if look:
            png=folder/f'station{stage}.png'
            if png.exists():image=digest(png)
            if p:
                m2=exposure(state,p['ms'],tm,pt,h)
                photo={'panel_'+k:v for k,v in m2.items()}
                if not m2['valid']:result='取证时未到位'
            if not (image and p.get('ms',tm+1)<=tm and p.get('action_id')==r['id']
                    and reading==p.get('expected')==p.get('predicted')):result='站牌证据不全'
        arrivals.append(dict(**info,status=result,ms=tm,x_m=state[k,0],y_m=state[k,1],
                   accepted=r['accepted'],panel=reading,panel_ms=p.get('ms',''),panel_sha=image,**photo,**m))
    for row in arrivals:
        if row['status']!='通过':
            flags.append(f"任务 {row['step']} {row['status']}")
            break
    stops=[r for r in arrivals if r['stage']]
    splits=np.r_[0,np.where(np.diff(obs[:,1])!=0)[0]+1,n]
    for j,(a,b) in enumerate(zip(splits,splits[1:])):
        need(np.all(obs[a:b,1]==j),'任务跳号')
        m=minima(path[159+a:160+b],room)
        g,_,_,look=data['tasks'][j]
        m['at_ms']=a*20+20*m.pop('position')
        intervals.append(dict(**header,step=j+1,stage=g+1,kind='取证' if look else '行走',
                              start_ms=a*20,end_ms=b*20,**m))
    if len(intervals)!=len(data['tasks']):flags.append('路线未完成')
    if stops[-1].get('ms')!=n*20:flags.append('未签收返程')
    if any(r['ms']!=s['end_ms'] for r,s in zip(arrivals,intervals) if 'ms' in r):flags.append('任务边界不符')
    if not flags:need(abs(sum(s['length_m'] for s in intervals)-np.linalg.norm(np.diff(path[159:],axis=0),axis=1).sum())<1e-7,'分段距离')
    obs_stops=[s for s in stops if 'ms' in s]
    row=dict(**header,checked=True,passed=not flags,error='，'.join(flags),reason=data['reason'],points=sum(x['status']=='通过' for x in stops[:3]),
             home=int(stops[-1]['status']=='通过'),status=' / '.join(x['status'] for x in stops),
             tasks=len(data['tasks']),executed=len(intervals),signed=len(replies),
             arrival_worst_mm=max([v['err_mm'] for v in obs_stops],default=None),
             angle_worst_deg=max([v['angle_deg'] for v in obs_stops],default=None),
             walk=sum(s['kind']=='行走' for s in intervals),duration_s=n*.02,
             segments=n+159,proxy_gap_mm=gap,**clearance,
             trace=str(trace.relative_to(root)),trace_sha=entry['npz'],review_sha=entry['decision'])
    return row,intervals,arrivals


def single(job):
    base,group,sid,model,room,entries=job
    header=dict(id=sid,label=room['label'],cohort='新增' if sid>='P65' else '原有',model=model)
    folder=f'{sid}_{model}_flat_clean'
    try:return inspect(base,Path(group)/folder,room,header,entries.get(folder))
    except (KeyError,ValueError,OSError,IndexError) as exc:
        return dict(**header,checked=False,passed=False,error=str(exc).replace(str(base),'.')),[],[]


def paired(rows):
    return len(set(r['id'] for r in rows if r['passed'] and r['model']==MODELS[0])
               &set(r['id'] for r in rows if r['passed'] and r['model']==MODELS[1]))


def stats(rows):
    complete=[r for r in rows if r['checked']]
    summary=dict(expected=len(rows),checked=len(complete),passed=sum(r['passed'] for r in rows),
                 both=paired(rows),failed=[r for r in rows if not r['passed']])
    if complete:
        for k in ('segments','length_m','points','home','walk','signed','duration_s'):
            summary[k]=sum(r[k] for r in complete)
        for k in ('gap_mm','proxy_gap_mm','lower_m','arrival_worst_mm','angle_worst_deg'):
            op=max if 'worst' in k else min
            summary[k]=op([r[k] for r in complete if r[k] is not None],default=None)
        summary['tightest']=min(complete,key=lambda r:r['gap_mm'])
    return summary


def launch(base,out,old_only):
    rooms=maps(base,old_only)
    need(out.resolve().is_relative_to(HERE) and out!=HERE,'output inside verification directory only')
    out.mkdir()
    queue=[];evidence={}
    scripts=['mission','sight','bus','fusion','land','land_camera']
    frozen={name:digest(SRC/'s2r_jointloop'/(name+'.py')) for name in scripts}
    for i,g in enumerate(SERIES[:2] if old_only else SERIES):
        path=base/g;design=read(path/'design.json')
        if i==2:need(design['maps']==digest(path.parent/'地图.json'),'地图变更')
        code={k.removesuffix('.py'):sha for k,sha in design['code'].items()}
        need(all(code[k]==v for k,v in frozen.items()),'基准代码发生变更')
        evidence[g+'/design.json']=digest(path/'design.json')
        records={}
        if (path/'results.json').exists():
            evidence[g+'/results.json']=digest(path/'results.json')
            index=read(path/'results.json')
            records={x['name']:x for x in index}
            need(len(records)==len(index),'duplicated run')
        lo,hi=((1,42),(43,48),(65,76))[i]
        jobs=[(f'P{k:02}','flat',model,'clean',900000) for k in range(lo,hi+1) for model in MODELS]
        need(sorted(jobs)==sorted(map(tuple,design['tasks'])),'任务清单不符')
        for sid,_,model,_,_ in jobs:queue.append((base,g,sid,model,rooms[sid],records))
    with ProcessPoolExecutor(max_workers=2) as pool:batches=list(pool.map(single,queue))
    rows=[r for r,_,_ in batches]
    intervals=[m for _,q,_ in batches for m in q]
    arrivals=[m for _,_,q in batches for m in q]
    summary={k:stats([r for r in rows if k=='合计' or r['cohort']==k]) for k in ['合计','原有','新增']}
    summary['design']=evidence;summary['code']=frozen
    summary['sources']={k:digest(SRC/k) for k in OLD}
    summary['script']=digest(Path(__file__))
    summary['families']=dict(Counter(v['family'] for v in rooms.values()))
    summary['unique']=len(set(z['hash'] for z in rooms.values()))
    write(out/'地图.json',rooms)
    write(out/'摘要.json',summary)
    sheet(out/'逐圈.csv',rows)
    sheet(out/'逐段.csv',intervals)
    sheet(out/'逐项回执.csv',arrivals)
    sheet(out/'三点与返程.csv',[r for r in arrivals if r['stage']])
    sheet(out/'布局.csv',[dict(id=k,label=v['label'],family=v['family'],challenge=v['challenge'],
            width=v['size'][0],height=v['size'][1],boxes=len(v['boxes']),occupied_m2=v['occupied_m2'],
            digest=v['hash'],duplicate=v['duplicate']) for k,v in rooms.items()])
    print({k:v for k,v in summary['合计'].items() if k not in ['failed','tightest']})
    for r in summary['合计']['failed']:print(r['id'],r['model'],r['error'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('visual',type=Path)
    ap.add_argument('folder')
    ap.add_argument('--old-only',action='store_true')
    cfg=ap.parse_args()
    launch(cfg.visual,HERE/cfg.folder,cfg.old_only)

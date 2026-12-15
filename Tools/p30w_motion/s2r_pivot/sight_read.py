"""Read image evidence first. Only after optical estimates are fixed, open the attitude references."""
from pathlib import Path
import csv, json, sys
import numpy as np
from s2r_prefix.vision_motion import timing,matched,MOTHER,CLOCKS,eyes,CAMS,MS,jsonl,sha,require,table,write
from s2r_passage.ground_math import edges as transitions
from s2r_reserve.cam_eval import inverse
from .sight_math import interior,edges,aggregate,orientations,attitude_diff,yaw

ROOT=Path(__file__).resolve().parents[3]
PRIOR=ROOT/'unit_tests/task_p30w_s2r_prefix/main/连续'
PIN='6ec66292b7a1ac3797eef4672d20d4fdfb294bcfd6131ad5293f5115f1148d0a'
RAW='fe7e07b83c778f34dc595aca6110cf9f634051732aecec8b56cf3f40cf7e87f3'
SCANS={'base':('clock',0),'early20':('clock',-20),'early10':('clock',-10),
       'late10':('clock',10),'late20':('clock',20),'v4l2':('clock',-11),
       'smooth':('clock',0),'nominal':('nominal',0),'row':('row',0)}
METHODS=('chain','endpoints')
NAMES=('D1L','D1R','D2L','D2R')
LENGTH=400*MS

def anchors():
    require(sha(MOTHER)==RAW,'D archive')
    with np.load(MOTHER) as z:
        t=z['raw_target_send_ns']
        k=transitions(z['raw_target'])
    require(len(k)==7 and min(np.diff(t))>0,'board clock')
    return {event:int(t[j]) for event,j in zip(NAMES,k[3:],strict=True)}

def keypoints(memo,images,i,j):
    if (i,j) not in memo:memo[i,j]=matched(images[i],images[j])
    return memo[i,j]

def optical(model,cam,rows,images,pair,method,scan,cache):
    i,j,weight=pair
    p,q,cells,closure=keypoints(cache,images,i,j)
    lens,shift=SCANS[scan]
    span=[f['smooth'] if scan=='smooth' else f['t']+shift*MS for f in rows]
    u,v=rows[i],rows[j]
    dt=(span[j]-span[i])/MS
    state=eyes.quality(rows[i:j+1])
    rot=None
    if state=='ok':
        if len(p)<18 or np.any(np.ptp(p,0)<[180.,70.]):state='few'
        else:
            try:rot=inverse(p,q,cam,model[cam,lens],dt)
            except ValueError as exc:state=str(exc)
    return rot,dict(first=int(u['seq']),last=int(v['seq']),begin=int(span[i]),end=int(span[j]),
         weight=weight,length_ms=dt,tracks=len(p),cells=len(np.unique(cells)),closure_px=closure,
         state=state,z_deg=None if rot is None else np.degrees(rot[2]))

def extract():
    path,digest=CLOCKS['D']
    require(sha(path)==digest,'camera indices')
    sequence=jsonl(path)
    model=eyes.camera_model()
    frames=[];groups=[];evidence=[]
    for event,start in anchors().items():
        for k,cam in enumerate(CAMS):
            rows=eyes.frames('D',cam,start-162*MS,start+562*MS)
            cache={}
            images=[]
            for f,im,checked in timing(cam,sequence[k::2],rows):
                require(f['sha256']==checked,'image source')
                images.append(im)
                frames.append(dict(event=event,cam=cam,seq=f['seq'],segment=f['segment'],idx=f['idx'],
                       v4l2=f['mono'],board_ns=f['board_ns'],adjusted_ns=f['t'],
                       smooth_ns=f['smooth'],unc_ns=f['unc'],sha256=checked))
            for scan,(lens,shift) in SCANS.items():
                timeline=[f['smooth'] if scan=='smooth' else f['t']+shift*MS for f in rows]
                require(None not in timeline,'camera clock')
                t=np.asarray(timeline,dtype=np.int64)
                for method in METHODS:
                    meta=dict(event=event,cam=cam,method=method,scan=scan)
                    links=edges(t,start,start+LENGTH,method)
                    subset=interior(t,start,start+LENGTH,links)
                    require(subset and all(i<j for i,j,w in subset),'inner edges')
                    exact=[]
                    vectors=[]
                    used=[]
                    failures=[]
                    for pair in links:
                        z,record=optical(model,cam,rows,images,pair,method,scan,cache)
                        item=dict(**meta,**record)
                        evidence.append(item)
                        if z is not None:
                            vectors.append((z,pair[2]))
                            used.append(pair)
                            i,j,w=pair
                            if (i,j,1.) in subset:exact.append((z,1.))
                        else:
                            failures.append(str(item['first'])+'-'+str(item['last'])+' '+item['state'])
                    covered=sum((t[j]-t[i])*w for i,j,w in links)/MS
                    require(abs(covered-400.)<1e-6,'weights')
                    ok=not failures
                    optic=np.degrees(aggregate(vectors,method)[2]) if ok else None
                    groups.append((dict(**meta,start_ns=start,status='ok' if ok else 'missing',
                         edges=len(links),valid=len(used),missing='|'.join(failures) or None,
                         span_from=(t[links[0][0]]-start)/MS,span_to=(t[links[-1][1]]-start)/MS,
                         inner_ms=(t[subset[-1][1]]-t[subset[0][0]])/MS,
                         inner_from=(t[subset[0][0]]-start)/MS,inner_to=(t[subset[-1][1]]-start)/MS,
                         inner_optic=np.degrees(aggregate(exact,method)[2]) if len(exact)==len(subset) else None,
                         support_ms=sum((t[j]-t[i])*w for i,j,w in used)/MS,optic=optic),t,links))
    return frames,evidence,groups

def sources():
    require(sha(PRIOR/'回执.json')==PIN,'rollouts')
    receipt=json.loads((PRIOR/'回执.json').read_text())
    require(sha(MOTHER)==RAW,'reference')
    with np.load(MOTHER) as z:
        yield 'imu',z['raw_imu_send_ns'],z['raw_imu'][:,6:10],10*MS
    for name in ('sr9','full'):
        path=PRIOR/(name+'.npz')
        require(sha(path)==receipt['hashes'][name],'trajectory')
        with np.load(path) as z:
            require(len(z['t'])==2611 and np.all(np.diff(z['t'])==20*MS),'continuous')
            yield name,z['t'],z['x'][:,[4,5,6,3]],20*MS

def next_motion(groups):
    with np.load(MOTHER) as z:
        t=z['raw_cmd_send_ns']
        active=np.flatnonzero(np.any(z['raw_cmd']!=0,axis=1))
    for item,times,links in groups:
        a=item['start_ns']
        after=active[t[active]>a]
        end=t[after[0]] if len(after) else None
        item['next_cmd_ms']=(end-a)/MS if end is not None else None
        item['cross_next']=int(end is not None and times[links[-1][1]]>=end)
        require((end is None or end>a+LENGTH) and t[-1]>=times[links[-1][1]],'movement bound')

def references(groups):
    for tag,t,xyzw,limit in sources():
        for item,times,links in groups:
            origin=item['start_ns']
            sl=slice(t.searchsorted(times[0])-1,t.searchsorted(times[-1])+1)
            rot=orientations(t[sl],xyzw[sl],times,limit)
            exact=orientations(t[sl],xyzw[sl],np.array([origin,origin+LENGTH]),limit)
            proj=aggregate([(attitude_diff(rot,i,j),w) for i,j,w in links],item['method'])
            proxy=float(np.degrees(proj[2]))
            target=float(np.degrees(attitude_diff(exact,0,1)[2]))
            sub=interior(times,origin,origin+LENGTH,links)
            item[tag+'_inner']=float(np.degrees(aggregate([(attitude_diff(rot,i,j),w) for i,j,w in sub],item['method'])[2]))
            item[tag]=proxy
            item[tag+'_yaw']=float(np.degrees(np.diff(yaw(exact))[0]))
            item[tag+'_target']=target
            item[tag+'_interp']=proxy-target
            item[tag+'_delta']=None if item['optic'] is None else proxy-item['optic']
    return [row[0] for row in groups]

def main(out):
    f,e,g=extract()
    out.mkdir()
    table(out/'影像.csv',f)
    table(out/'配准.csv',e)
    table(out/'纯视觉.csv',[item for item,_,_ in g])
    next_motion(g)
    rows=references(g)
    table(out/'对照.csv',rows)
    summary=[]
    for item in rows:
        if item['scan']!='base':continue
        prefix={k:item[k] for k in ('event','cam','method')}
        grp=[q for q in rows if all(q[k]==v for k,v in prefix.items())]
        valid=[q for q in grp if q['status']=='ok']
        summary.append(dict(**prefix,base=item['optic'],base_status=item['status'],inner=item['inner_optic'],
               n=len(grp),accepted=len(valid),cross_next=sum(q['cross_next'] for q in grp),
               **{k+'_'+name:fun([q[k] for q in valid]) if valid else None
                  for k in ('optic','imu_delta','sr9_delta','full_delta','imu_interp')
                  for name,fun in [('min',min),('max',max)]}))
    table(out/'汇总.csv',summary)
    write(out/'校验.json',dict(offline=True,deploy=False,device=False,source=RAW,trajectory_pin=PIN,
        image_ids=CLOCKS['D'][1],lens=sha(eyes.LENS/'模型.csv'),scans=SCANS,clock='board + 11 ms',length_ns=LENGTH,
        code={x.name:sha(x) for x in (Path(__file__),Path(__file__).with_name('sight_math.py'))},
        origin=anchors(),files={x.name:sha(x) for x in sorted(out.glob('*.csv'))},
        cv2=eyes.cv2.__version__,numpy=np.__version__))
    print(len(f),len(e),len(g))
    for r in rows:
        if r['scan']=='base':print(*(r[k] for k in ['event','cam','method','missing']),
               *(None if r[k] is None else round(r[k],3) for k in ['optic','imu','sr9','full','imu_interp']))

if __name__=='__main__':main(Path(sys.argv[1]))

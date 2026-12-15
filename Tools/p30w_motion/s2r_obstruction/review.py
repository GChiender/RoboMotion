"""Independent evidence checks for authorization, station evidence and geometry."""
import json,csv,sys
from collections import Counter
from pathlib import Path
import numpy as np
from hashlib import sha256
from .source import load,put,require,sha,HERE,PRIOR,read,MODES
from .extend import extra as extension
from .clear import audit
from .route import compile_route,augment
from .optic_gate import StationGate
from .optic import render
from .settle import todo
from concurrent.futures import ProcessPoolExecutor

def check_controls(events,c):
    require(np.array_equal(c[:,0],20*np.arange(len(c))+c[0,0]),'control timeline')
    allowed=np.zeros(len(c),bool)
    sign=None
    cursor=-1
    prev=None
    for e in events:
        if prev:
            require(prev['ms']<e['ms'] and (prev['job']!=e['job'] or e['ms']-prev['ms']<=250),'observation gap')
        if e['status']=='ACCEPTED':
            require(e['stopped'] and sign is None and e['active'],'grant')
            sign=e['active']
            start=e['ms']
            cursor+=1
        if sign is not None:
            require(sign==e['active'] and e['ms']-start<30000,'wrong action')
            if e['status'] not in ('ACCEPTED','RUNNING'):
                a,b=(int((x-c[0,0])/20) for x in (start,e['ms']))
                require(0<=a<b<=len(c) and np.all(np.isin(c[a:b,1],[cursor,-1])),'range')
                allowed[a:b]=c[a:b,1]==cursor
                sign=None
        prev=e
    require(np.all((c[:,1]>=0)==allowed) and np.all(c[~allowed,2:]==0.),'unauthorized command')
    lim=np.array([.02,.02,.04])
    prev=np.vstack((np.zeros((1,3)),c[:-1,2:5]))
    require(np.allclose(prev+np.clip(c[:,5:8]-prev,-lim,lim),c[:,2:5],atol=1e-10,rtol=0),'ramp')
    return int(allowed.sum())

def check_sign(f,d,path,scene,plan):
    board=d['sign']
    if not board:
        require(not (f/'sign.npz').exists(),'phantom image')
        return 0
    gate=StationGate()
    with np.load(f/'sign.npz',allow_pickle=False) as z:images=z['rgb']
    require(len(images)==3 and board['apply_ms']==board['ms']+600,'timing')
    for row,im in zip(board['samples'],images,strict=True):
        pose=path[(row['ms']+3200)//20].tolist()
        new=render(scene,plan['legs'][0],pose,board['signal'])
        require(pose==row['pose'] and np.array_equal(im,new) and sha256(im.tobytes()).hexdigest()==row['sha256'],'sensor')
        out=gate.sample(row['ms']+100,True,row['ms'],new)
        require(all(row[k]==v for k,v in out.items()),'decision')
    require(out['decision'].removeprefix('review_')==board['reading'],'signal')
    return len(images)

def inspect(job):
    root,arm,site,mode,entry,expected=job
    m,scene,cfg=entry
    branch='wait' if root.name in ('延长','扩展') else arm
    tags=dict(site=site,mode=mode,arm=branch)
    f=root/arm/(site+'_'+mode)
    d=json.loads((f/'log.json').read_text())
    require(d['offline'] and not d['hardware'] and (site,mode,arm)==(d['site'],d['mode'],d['arm']),'id')
    with np.load(f/'trace.npz',allow_pickle=False) as z:raw,c,mit=z['state'],z['control'],z['mit']
    n=(d['ms']+3200)//20
    require(raw.shape==(n+1,46) and c.shape==(n,8) and c[0,0]==-3200 and mit.shape==(n,16,6) and
        all(np.isfinite(x).all() for x in (raw,c,mit)) and np.allclose(np.linalg.norm(raw[:,3:7],axis=1),1.),'states')
    path=raw[:,[0,1,-1]]
    extra=cfg.get(mode,{'extra':[]})['extra']
    events=d['events']
    ticks=check_controls(events,c)
    check=audit(scene,extra,path,d['switch'])
    signals=check_sign(f,d,path,augment(scene,extra),cfg['normal']['result'])
    if d['switch'] is not None:
        require(extra and d['switch']*20-3200==(0 if mode=='reject' else d['sign']['ms']),'activation')
    else:require(not extra or not signals,'missing closure')
    require(d['plans'][0]==cfg['normal']['result'],'route')
    if len(d['plans'])>1:
        require(d['plans'][1]==cfg[mode]['result'] and d['sign']['decision']=='replan','replacement')
        cancelled=next(e for e in events if e['status']=='CANCELLED')
        follow=[e for e in events if e['ms']>cancelled['ms']]
        grants=[e for e in follow if e['status']=='ACCEPTED']
        clear=[e['ms'] for e in follow if e['ok']]
        require(follow[0]['block'] and all(e['job']!=cancelled['job'] for e in follow) and
            len(clear)>=11 and clear[-1]-clear[0]>=2000 and max(np.diff(clear))<=250 and
            all(e['ms']>clear[-1] for e in grants),'stale mission')
    reported=[e for e in events if e['report']]
    steps=[x for x in d['replies'] if x['success']]
    grants=[e for e in events if e['status']=='ACCEPTED']
    rows=[]
    for i,(ack,item) in enumerate(zip(reported,steps,strict=True)):
        require(ack['active']==item['action']==grants[i]['active'] and ack['report']==item['error'][:2]
                and ack['ms']==item['end_ms'] and ack['stopped'],'wrong receipt')
    for i,item in enumerate(d['replies']):
        idx=(item['end_ms']+3200)//20
        x,y,h=path[idx]
        mm=np.hypot(x-item['end'][0],y-item['end'][1])*1000
        err=abs(np.degrees(np.arctan2(np.sin(h-item['yaw']),np.cos(h-item['yaw']))))
        peak=np.linalg.norm(raw[idx-24:idx+1,7:9],axis=1).max()
        spin=np.abs(raw[idx-24:idx+1,12]).max()
        require(abs(mm-1000*item['error'][0])<.002 and abs(err-item['error'][1])<.001,'pose')
        if item['success']:require(all(0<=v<=cap for v,cap in zip(item['error'],[.08,5.,.01,.05])),'stop check')
        rows.append(dict(**tags,idx=i,action=grants[i]['active'],station=item['station'],skill=item['step']['skill'],
            start_ms=item['start_ms'],end_ms=item['end_ms'],mm=mm,error_deg=err,success=int(item['success']),
            v_est=item['error'][2],yaw_est=item['error'][3],v_true=peak,yaw_true=spin,
            strict=int(peak<=.01 and spin<=.05 and mm<=80 and err<=5)))
    visits=d['visits']
    require(len({x['station'] for x in visits})==len(visits) and all(x['expected']==x['read'] for x in visits),'station')
    order=[x['station'] for x in visits]
    require(order==[x['station'] for x in steps if x['step']['skill']=='inspect'],'receipts')
    if d['outcome'] in ('complete','returned'):
        require(events[-1]['status']=='COMPLETED' and len(steps)==len(grants) and
            (sorted(order)==[1,2,3] if d['outcome']=='complete' else len(order)==1),'home')
    if d['outcome']=='refused':require(not grants and not ticks,'refused')
    if d['outcome'] in ('unconfirmed','stopped'):
        require(events[-1]['status']=='CANCELLED' and d['sign'] and
                not any(e['ms']>=d['sign']['ms'] for e in grants),'stop')
    actual=d['outcome']
    k=(d['ms']+3200)//20
    end_m=float(np.linalg.norm(path[k,:2]-scene['start']))
    rate=float(np.linalg.norm(raw[k-24:k+1,7:9],axis=1).max())
    spin=float(np.abs(raw[k-24:k+1,12]).max())
    done=actual==expected and check['safe'] and (actual not in ('complete','returned') or end_m<=.08)
    receipt=all(x['strict'] for x in rows if x['success'])
    stricter=done and rate<=.01 and spin<=.05 and receipt
    result=dict(**tags,label=m['label'],family=m['family'],expected=expected,outcome=actual,matched=int(done),
        strict=int(stricter),visits=len(order),order='-'.join(map(str,order)),intervention=len(d['plans'])-1,
        seconds=d['ms']/1000,meters=np.linalg.norm(np.diff(path[160:,:2],axis=0),axis=1).sum(),home_m=end_m,
        contact=int(check['contact']),lower_m=check['lower_m'],closest=check['obstacle'],sampled_m=check['sampled_m'],
        substeps=check['substeps'],ticks=n,permit=ticks,signals=signals,grants=len(grants),accepted=len(steps),
        corrections=sum(bool(x['action']) for x in d['choices']),sign=d['sign'].get('reading',''),
        mark_ms=d['sign'].get('ms',-1),status=events[-1]['status'],v_end=rate,w_end=spin,
        peak_mm=max((x['mm'] for x in rows),default=None),peak_deg=max((x['error_deg'] for x in rows),default=None),
        folder=f.relative_to(root.parent).as_posix(),digest=sha(f/'trace.npz'),ledger=sha(f/'log.json'))
    ids=sorted(set([*range(160,len(path),25),n]+[160+x['end_ms']//20 for x in d['replies']]))
    xy=[dict(**tags,ms=i*20-3200,x=round(path[i,0],5),y=round(path[i,1],5),heading=round(path[i,2],5)) for i in ids]
    motors=[dict(**tags,joint=j+1,qmin=raw[160:,13+j].min(),qmax=raw[160:,13+j].max(),
        dq_peak=np.max(abs(raw[160:,29+j])),kp=mit[160:,j,3].max(),kd=mit[160:,j,4].max(),
        qref_peak=np.max(abs(mit[160:,j,0])),dqref_peak=np.max(abs(mit[160:,j,1]))) for j in range(16)]
    return result,rows,xy,motors

def dump(dest,rows):
    with dest.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def jobs(a):
    expected={(r['site'],r['mode']):r['outcome'] for r in read(PRIOR/'三十类/任务.csv')}
    data=load()
    for name,entries in [('实跑',json.loads((a/'冻结.json').read_text())['runs']),('延长',todo(data)),('扩展',extension(data))]:
        for arm,s,m in entries:
            root=a/name
            if not (root/arm/(s+'_'+m)/'log.json').exists() and name=='实跑':root=a/'拒发复现'
            yield root,arm,s,m,data[s],expected.get((s,m),'unconfirmed')

def score(a,dest,n):
    matrix=list(jobs(a))
    require(len(matrix)==540,'size')
    with ProcessPoolExecutor(n) as pool:allrows=list(pool.map(inspect,matrix))
    dest.mkdir()
    runs=[t[0] for t in allrows]
    dump(dest/'工单.csv',runs)
    for i,name in enumerate(['回执','轨迹','逐轴'],1):dump(dest/(name+'.csv'),[x for t in allrows for x in t[i]])
    rows=[]
    for arm in ('baseline','policy','wait'):
        for m in (*MODES,'all'):
            group=[x for x in runs if x['arm']==arm and (x['mode']==m or m=='all')]
            counts=Counter(x['outcome'] for x in group)
            if not group:continue
            rows.append(dict(arm=arm,mode=m,total=len(group),matched=sum(x['matched'] for x in group),
                strict=sum(x['strict'] for x in group),minimum=min(x['lower_m'] for x in group),
                **{k:counts[k] for k in ('complete','returned','stopped','unconfirmed','refused','off_target','review','timeout')}))
    dump(dest/'分组.csv',rows)
    put(dest/'地图.json',{s:dict(info=m,scene=g,plans=p) for s,(m,g,p) in load().items()})
    print('missions,steps,axes,ticks,pixels,grants,success,strict',
          len(runs),sum(len(x[1]) for x in allrows),len(runs)*16,
          *[sum(x[k] for x in runs) for k in ('ticks','signals','grants','matched','strict')])
if __name__=='__main__':score(HERE,Path(sys.argv[1]),int(sys.argv[2]))

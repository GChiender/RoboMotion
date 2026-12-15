"""Causal synthetic receipt/pose generator, independent of real sensors, local scripts only."""
import sys,json,csv,math
from pathlib import Path
from contextlib import closing
from concurrent.futures import ProcessPoolExecutor
from .receipt_gate import ReceiptGate,dc,require
from .gate_proof import example
from .gate_sweep import MAPS,routes
from .rgb_read import write,digest,put

FAULTS=('map_route','action','mission','index','site','yaw','speed','past_pose','future_pose','missing_ack','source','clock')
WINDOWS=('stale','missing','offset','binding','new')
def proof(g,t):
    bind=g.binding(t)
    x,y,yaw=g.goal
    return (dict(bind,source='action_monitor',success=True),
        dict(bind,source='local_pose',x=x+.02,y=y,yaw=yaw+math.radians(1.),vx=0.,vy=0.,wz=0.))

def wrong(g,t,kind):
    a,p=proof(g,t)
    if kind=='missing_ack':return None,p,'ack_absent'
    updates={'map_route':dict(map_route='0'*64),'action':dict(action='another'),
            'mission':dict(mission='another'),'index':dict(index=p['index']+1),
            'site':dict(site='P00'),'yaw':dict(yaw=g.goal[2]+math.radians(5.1)),
            'speed':dict(vx=.01001),'past_pose':dict(ms=t-1),'future_pose':dict(ms=t+1),
            'source':dict(source='model'),'clock':dict(clock='system')}
    result={'speed':'not_stopped','yaw':'heading','past_pose':'pose_ms','future_pose':'pose_ms'}
    return a,dict(p,**updates[kind]),result.get(kind,'pose_'+kind)

def run(job):
    site,m,mode,pattern=job
    bounds=[];episodes=[]
    with closing(ReceiptGate(site,m,mode,'verify-'+pattern)) as g:
        queue=g.tick(0,example(site,0))
        attempts=[x['status'] for x in queue['model']['attempts']]
        require(queue['status']=='QUEUED' and attempts==(['TIMEOUT','OK'] if mode=='hybrid' else ['OK']),'initial')
        t=0
        for i,task in enumerate(g.d.steps):
            def tick(status,reason,ack=None,pose=None,loss=False,operator=None,stage=None):
                nonlocal t
                t+=200
                r=g.tick(t,None if loss else example(site,t),ack=ack,pose=pose,operator=operator)
                require(r['status']==status and r['proof']==reason,(site,i,stage,status,r))
                advance=status in ('COMPLETED','STEP_DONE')
                require(r['cursor']==i+int(advance) and advance==r['forwarded'] and not r['pending'],'cursor')
                require(('EXECUTE' in r['effects'])==(status=='ACCEPTED') and 'RESUME' not in r['effects'],'motion')
                if status in ('PAUSED','HOLD'):
                    require('STOP' in r['effects'] and g.state['active']==act,'while blocked')
                if stage:
                    bounds.append(dict(site=site,mode=mode,pattern=pattern,index=i,stage=stage,
                        ms=t,ack_ms=ack and ack['ms'],pose_ms=pose and pose['ms'],reason=reason,status=status,
                        cursor=r['cursor'],pending=int(r['pending']),forwarded=int(r['forwarded']),effects='|'.join(r['effects'])))
                return r
            act=tick('ACCEPTED','idle')['action_id']
            goal=g.goal
            start=t
            terminal='COMPLETED' if i==len(g.d.steps)-1 else 'STEP_DONE'
            kind=FAULTS[(int(site[1:])+i)%len(FAULTS)]
            operator=(i+int(site[1:]))%2==0
            if pattern=='paused':
                old,old_pose=proof(g,t+200)
                if operator:tick('PAUSED','paused',old,old_pose,operator='pause',stage='operator')
                else:tick('HOLD','veto',old,old_pose,loss=True,stage='range')
                for j,stage in enumerate(WINDOWS):
                    for k in range(10):
                        if not k:
                            tick('HOLD','clearing',*proof(g,t+200),operator='resume' if operator and j==0 else None)
                        else:tick('HOLD','clearing')
                    a,p=proof(g,t+200)
                    if stage=='stale':tick('HOLD','ack_ms',old,p,stage=stage)
                    if stage=='missing':tick('HOLD','pose_absent',a,None,stage=stage)
                    if stage=='offset':tick('HOLD','position',a,dict(p,x=goal[0]+.081),stage=stage)
                    if stage=='binding':
                        a,p,reason=wrong(g,t+200,kind)
                        tick('HOLD',reason,a,p,stage=kind)
            result=tick(terminal,'fresh',*proof(g,t+200),stage='confirmed')
            require(result['feedback']['action_id']==act,'wrong action receipt')
            episodes.append(dict(site=site,mode=mode,pattern=pattern,index=i,skill=task['skill'],
                 binding=g.digest,action=act,trial=kind if pattern=='paused' else 'baseline',
                 x=goal[0],y=goal[1],yaw=goal[2],start_ms=start,confirmed_ms=t,cursor=result['cursor'],
                 position_m=result['feedback']['error_m'],angle_deg=result['feedback']['error_deg'],
                 ticks=(t-start)//200+1,status=terminal))
        require(g.state['terminal']=='COMPLETED','route end')
    return episodes,bounds

def sweep(folder,dest):
    data=routes(folder)
    maps=json.loads((folder/'全图制动01/地图.json').read_text())
    jobs=[(s,m,mode,pattern) for mode in dc.MODES for pattern in ('normal','paused') for s,m in sorted(maps.items())]
    events=[];actions=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k,(a,b) in enumerate(pool.map(run,jobs)):
            actions+=a;events+=b
            if k%30==29:print(k+1,len(actions),flush=True)
    require(len(actions)==4*sum(v['steps'] for v in data),'coverage')
    dest.mkdir()
    write(dest/'actions.csv',actions);write(dest/'events.csv',events)
    info=dict(routes=len(jobs),maps=MAPS,actions=len(actions),events=len(events),ticks=len(jobs)+sum(v['ticks'] for v in actions),
              python=sys.version.split()[0],cases=FAULTS,architectures=dc.MODES)
    put(dest/'run.json',info)
    print(info)
if __name__=='__main__':sweep(Path(sys.argv[1]),Path(sys.argv[2]))

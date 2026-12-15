"""Post-run offline replay from traces and delayed observations, without hooks into the solver."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import sys,math,numpy as np
from s2r_earlystop import grade as old,coast_data
from s2r_sweep.study import capped
from s2r_traction.hold_run import gc,instant
from .experiment import require,load,sha,run
from . import experiment as ex,develop,final,nose,steer,arrival_score
from .context import HERE,write
from .station import audit_panel

def rgb_complete(frames,end):return frames==end//100+1

def spec_for(name):
    if name in final.GROUPS:return final.plan(name)
    if name in nose.RATES:return develop.plan(name)
    return ex.development(name)

def forecast(q,g,yaw,row):
    from s2r_mission import controller
    raw=gc.approach(q,g,yaw,True)
    if row[0]!=1 or int(row[1])!=row[1] or np.max(abs(np.subtract(raw,row[2:5])))>1e-10:raise ValueError('prior input')
    along=controller.components(*q[:2],gc.heading(q),g,yaw)[0]
    value=controller.adjust(raw,along,int(row[1]),True)
    if np.max(abs(np.subtract(value,row[5:])))>1e-10:raise ValueError('prior output')
    return value

def controls(p,r,doc,item,scene,rate):
    ob,req,cmd,depth,_=arrival_score.time_series(p)
    begin=[*doc['tasks'][0][1],doc['tasks'][0][2]]
    pos=next((i for i,t in enumerate(doc['geometry']) if t['goal']==begin),None)
    upper=angle=accepted=None
    if pos is not None:
        _,_,fit,_,accepted=arrival_score.recheck(scene,doc,pos,begin,ob,depth)
        upper=1000*(fit['error_m']+fit['position_pad_m'])
        angle=fit['error_deg']+fit['yaw_pad_deg']
    r.update(first_mm=upper,first_deg=angle,first_ack=accepted,correction=None,edits=0,first_edit_ms=None,
             max_change_y=0.,max_change_w=0.,forward_at_edit=None,rate=rate)
    if not item.get('updates'):return
    base=next(z for z in p.parents if z.name=='lookout')
    path=base/(r['site']+'-correction.npz')
    require(sha(path)==item['updates'],'correction log')
    with np.load(path) as z:a=z['updates']
    with np.load(base/'mask/alert'/(r['site']+'.npz')) as z: policy=z['log']
    require(policy.shape==(len(ob),8) and np.isfinite(policy).all(),'policy clock')
    indices=np.flatnonzero(req.any(1))
    require(len(indices)==len(a) and np.array_equal(a[:,:2],ob[indices,2:4]) and
            ob[indices,17].all() and np.isfinite(a).all(),'actuation log')
    changed=np.flatnonzero((a[:,7:10]!=a[:,10:]).any(1))
    require(not (a[:,7]!=a[:,10]).any(),'longitudinal command')
    targets=np.array([[*g,h,*([*scene['start']] if i==0 else doc['tasks'][i-1][1])] for i,(_,g,h,_) in enumerate(doc['tasks'])])
    np.testing.assert_array_equal(targets[ob[indices,1].astype(int)],a[:,2:7])
    # All modifications are opt-in on forward-bearing short legs, only while permitted.
    mask=(np.hypot(a[:,2]-a[:,5],a[:,3]-a[:,6])<=.4000001)&(a[:,7]>0)
    require(mask[changed].all(),'unexpected edit')
    for i in np.flatnonzero(mask):
        k=indices[i]
        x,y,h=ob[k,2:5]; q=instant(x,y,round(h,5))
        g=a[i,2:4];yaw=a[i,4];start=a[i,5:7]
        raw=forecast(q,g,yaw,policy[k])
        u=gc.variant.adjust('center',q,g,yaw,start,raw)
        if raw[0]<=0:v=u
        elif rate:v=nose.assist(rate,q,g,yaw,start,u)
        else:v=steer.correct(q,g,yaw,start,u)
        if np.max(abs(a[i,7:]-np.r_[u,v]))>1e-10:raise ValueError('bearing')
        candidate=capped('slow',q,start,v)
        require(np.max(abs(req[k]-candidate))<1e-10,'speed envelope')
    r.update(correction=sha(path),edits=len(changed))
    if len(changed):
        ii=indices[changed]
        require(req[ii,0].min()>0 and not ob[ii,7].any() and not ob[ii,18].any(),'state')
        r.update(first_edit_ms=int(ii[0]*20),max_change_y=float(np.max(abs(a[changed,11]-a[changed,8]))),
            max_change_w=float(np.max(abs(a[changed,12]-a[changed,9]))),forward_at_edit=float(np.min(req[ii,0])))

def score(args):
    root,spec,item=args
    b,s,k=item['episode'][:3]
    rec=spec['programs'][b];d=spec['cases'][b];short=rec['parent']=='短段'
    with nullcontext() if short else ex.newworld.scene(rec['key']):
        row=old.previous.images(root,d,item)
    p=root.parent/row['source']
    doc=load(p.with_name('review.json'))
    old.audit_graph(row,p,doc,item)
    if not short:
        for event in doc['events']:
            x,y,z,accepted=event['credit']
            require(accepted==ex.credit.clear(event['ms'],event['signal']['clearance_confirmed'],x,y,z),'credit')
            if x and y and not accepted:require(not event['permit'] and 'RESUME' not in event['effects'],'early grant')
        for lo,t,since in doc['restarts']:require(t-since>=2500 and t-lo<8000,'credit budget')
    rate=spec.get('rate',spec.get('final',{}).get('selected',0.))
    controls(p,row,doc,item,d['cfg']['maps'][s],rate)
    path=next(z for z in p.parents if z.name=='lookout')/'mask/alert'/(s+'-rgb.npz')
    row.update(rgb=sha(path),rgb_complete=int(rgb_complete(row['frames'],row['end_ms'])),raw=None,
        monitor=sha(p.parent.parent/'monitor.npz'),split6=0,split12=0,mit_edits=0,blocked_edits=0,
        fixture=rec['fixture'],alarm_signed=0,normal_blocked=0,fault_seen=0,refusal=0)
    if root.name in final.GROUPS:require(row['rgb_complete'],'missing RGB')
    stations=[]
    if rec['fixture']:
        with patch.object(ex.fixtures,'source',ex.program):
            if doc['checks']:stations=audit_panel(row,p,doc)
            else:require(not list(p.parent.glob('station*.png')) and len((p.parent.parent/'panel.jsonl').read_text().splitlines())==1,'unexpected panels')
        require(sum(z['accepted'] and z['vote']==z['truth'] for z in stations)==row['panels'],'station clock')
        row.update(alarm_signed=sum(z['alarm_signed'] for z in stations),normal_blocked=sum(z['normal_blocked'] for z in stations),
                   fault_seen=sum(z['truth']=='alarm' for z in stations),refusal=sum(z['truth']=='alarm' and not z['accepted'] and not z['pending'] for z in stations))
        _,changes,choices,ob,_=coast_data.decode(p,row,item['raw'],'split')
        row.update(raw=item['raw'],split6=sum(v==6 for v in choices.values()),split12=sum(v==12 for v in choices.values()),
            mit_edits=int(changes.sum()),blocked_edits=int((changes&(ob[:,7]>0)).sum()))
        if row['review_ms'] is not None:require(not changes[row['review_ms']//20:].any(),'edit after REVIEW')
    return row,stations

def evaluate(root,out,n):
    spec=spec_for(root.name)
    receipt=load(root/'回执.json')
    require(spec==load(root/'设计.json') and spec['jobs']==[v['episode'] for v in receipt],'ledger')
    with ProcessPoolExecutor(n) as pool:res=list(pool.map(score,[(root,spec,r) for r in receipt]))
    rows=[r for r,_ in res]
    votes=[r for _,group in res for r in group]
    out.mkdir(exist_ok=True)
    tables={root.name:rows}
    if votes:tables[root.name+'签收']=votes
    if root.name=='新图':tables['布局']=load(HERE/'地图.json')['table']
    hashes={}
    for key,data in tables.items():
        path=out/(key+'.csv')
        old.csv_out(path,data)
        hashes[path.name]=sha(path)
    write(out/(root.name+'.json'),dict(group=root.name,files=hashes,missions=len(rows),device=False,
        receipt=sha(root/'回执.json'),design=sha(root/'设计.json'),frames=sum(r['frames'] for r in rows)))
    print('MATCH',root.name,len(rows),len(votes),flush=True)
if __name__=='__main__':evaluate(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))

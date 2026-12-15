"""Compare the terminal speed caps against sealed, preselected ease runs."""
import math,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_drift import yaw_audit as audit
from s2r_dispatch.collate import csv_out,read
from .yaw import old,grid,load,sha,require,taper,FROZEN,run,sim,ROOT


def lock_series(c,off):
    """Reconstruct the earliest valid brake lock using only archived sensor readings."""
    steps=np.zeros(len(c),int)
    for left,right in old.score.ground.spans(np.arange(len(c)),off & (c[:,0]>=-1600)):
        invalid=np.flatnonzero(abs(c[left:right+1,1:5]).max(1)>=12.49)
        end=left+invalid[0] if len(invalid) else right+1
        good=abs(c[left:end,5:9]).max(1)<=.15
        if len(good)>=5:
            start=np.flatnonzero(np.convolve(good.astype(int),np.ones(5),'valid')==5)
            if len(start):
                a=left+start[0]+4
                steps[a:end]=np.minimum(np.arange(1,end-a+1),10)
    return steps


def bounded_check(row,z,h):
    c=h['clock']
    t=c[:,0]
    off=np.r_[np.ones(160,bool),abs(z['command']).max(1)<=1.e-10]
    require(np.array_equal(t,np.arange(-160,len(off)-160)*20),'actuator clock')
    stage=lock_series(c,off)
    require(np.array_equal(stage,c[:,10]),'bounded activation')
    starts=(stage==1)
    ix=np.maximum.accumulate(np.where(starts,np.arange(len(stage)),0))
    active=stage>0
    refs=np.where(active[:,None],c[ix,1:5],0)
    s=stage/10
    kd=(1-s)*c[:,9]+s*5
    expected=np.zeros((len(c),4,6))
    expected[:,:,0]=refs
    expected[:,:,3]=8*s[:,None]
    expected[:,:,4]=kd[:,None]
    expected[:,:,5]=60
    np.testing.assert_allclose(z['mit'][off[160:],-4:],expected[160:][off[160:]],rtol=0,atol=1.e-12)
    return np.flatnonzero(starts)-160


def pairs(src,original,out):
    plan=load(out/'冻结.json')
    require(plan['old']==sha(original/'SHA256SUMS')==FROZEN,'previous')
    for path,digest in plan['inputs'].items():require(sha(ROOT/path)==digest,path)
    catalog={}
    for part,stamp in plan['prior'].items():
        root=original/part
        require(sha(root/'运行.json')==stamp,'reference list')
        for r in load(root/'运行.json'):
            if r['case']=='normal':catalog['ease',r['site'],r['surface'],r['model']]=(root,r)
    seen=[]
    for item in load(out/'运行.json'):
        r=item['record'];mode=item['mode']
        k=(mode,r['site'],r['surface'],r['model'])
        root=out/mode
        f=audit.location(root,r)
        require(sha(f/'接近.npz')==item['approach'],'logged requests')
        catalog[k]=(root,r)
        seen.append(k)
    require(seen==list(grid())==[tuple(x) for x in plan['plan']],'grid')
    # Also reconstruct the original pre-yaw control for the anomalous turn.
    p=next(r for r in load(src/'运行.json') if audit.key(r)==('P84','DW','sr9','ramp','normal'))
    catalog['ramp','P84','DW','sr9']=(src,p)
    uses=[(('bounded_ease' if m=='bounded_cap' else 'ease',*k),(m,*k)) for m,*k in grid() if m!='bounded_ease']
    return {k:catalog[k] for k in dict.fromkeys([key for pair in uses for key in pair]+[('ramp','P84','DW','sr9')])},uses


def check_control(mode,root,r,maps):
    f=audit.location(root,r)
    with np.load(f/'接近.npz') as h,np.load(f/r['name']/'trace.npz') as z:
        l,obs,u=h['log'],z['observations'],z['requested']
    assert l.shape==(len(u),16)
    np.testing.assert_array_equal(l[:,0],obs[:,0])
    require(np.all(l[:,1]<=obs[:,17]),'motion subset')
    np.testing.assert_allclose(l[:,2:5],obs[:,2:5],rtol=0,atol=1.e-12)
    phase=0;step=-1;modified=[]
    starts={e['ms'] for e in load(f/r['name']/'review.json')['events'] if e['status']=='ACCEPTED'}
    mask=np.flatnonzero(l[:,10]!=l[:,13])
    tasks=sim.gc.plan(maps[r['site']])[1]
    expected=[]
    for row,log in zip(obs,l):
        if row[1]!=step or row[0] in starts:phase=0
        step=int(row[1])
        _,goal,h,inspect=tasks[step]
        require(list(log[5:8])==[*goal,h],'goal')
        permit=bool(row[17] and not inspect and not phase)
        require(permit==bool(log[1]),'phase')
        x,y,yaw=row[2:5]
        pose=[x,y,0,math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
        ease=old.adjust(pose,goal,h,permit,'ease')
        v=ease.copy()
        distance=(goal[0]-x)*math.cos(h)+(goal[1]-y)*math.sin(h)
        if mode=='cap' or mode=='bounded_cap' or (mode=='local' and row[1]==12):
            if .024<distance<.100:v[0]=min(v[0],.095+(.055/.076)*(distance-.024))
        expected.append([distance,*ease,*v])
        prev=tasks[step-1][1] if step else maps[r['site']]['start']
        desired=sim.gc.variant.adjust('center',pose,goal,h,prev,v) if any(v) else v
        modified.append(desired)
        if row[17] and not any(desired):phase+=20
        if not row[17]:phase=0
    np.testing.assert_allclose(u,modified,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(l[:,[8,10,11,12,13,14,15]],expected,rtol=0,atol=1.e-12)
    require(len(mask)>0 if mode!='bounded_ease' else len(mask)==0,'intervention')
    return mask


def timing(row,segs,root,r):
    folder=audit.location(root,r)
    with np.load(folder/r['name']/'trace.npz') as z,np.load(folder/'hold.npz') as h:
        v=h['peak_xy'][160:]*1000
        w=h['peak_spin'][160:]
        ob=z['observations']
        events=load(folder/r['name']/'review.json')['events']
        positive=[(e['ms'],'RESUME' if 'RESUME' in e['effects'] else e['status']) for e in events
                  if 'RESUME' in e['effects'] or e['status'] in ('COMPLETED','STEP_DONE')]
        row.update(no_confirm=0,lost_frames=0,early=0)
        for s in segs:
            a,b=s['at_ms']//20,s['end_ms']//20
            t=s['confirm_inclusive_ms']
            j=a+t//20 if t is not None else b
            row['no_confirm']+=int(t is None)
            lost=np.flatnonzero((v[j:b]>10)|(w[j:b]>.05))+j
            require(len(lost)==s['bad_frames'],'interval alignment')
            after,gap=None,None
            premature=False;invalid_stop=0
            if len(lost):
                row['lost_frames']+=len(lost)
                invalid_stop=ob[lost[lost+1<len(ob)]+1,6].sum()
                following=next(((ms,action) for ms,action in positive if ms>=j*20),None)
                if following:
                    ms,after=following
                    gap=ms-(lost[-1]+1)*20
                    premature=gap<(2500 if after=='RESUME' else 500)
                row['early']+=int(premature)
            s.update(step=int(ob[a,1])+1,peak_late_mm_s=v[j:b].max() if j<b else None,
                 peak_late_rad_s=w[j:b].max() if j<b else None,
                 lost_ms=int(lost[0])*20 if len(lost) else None,late_end_ms=int(lost[-1]+1)*20 if len(lost) else None,
                 accepted_next=invalid_stop,receipt=after,after_gap_ms=gap,premature=int(premature))
    return row


def validate_pair(k0,k1,catalog,mask,rows):
    root,r=catalog[k0];out,new=catalog[k1]
    with np.load(audit.location(root,r)/r['name']/'trace.npz') as a,np.load(audit.location(out,new)/new['name']/'trace.npz') as b:
        i=int(mask[0])
        require(np.array_equal(a['warm'],b['warm']),'warm')
        for field in ('plant','requested','command','mit','observations','torques'):
            require(np.array_equal(a[field][:i],b[field][:i]),field)
        require(np.array_equal(a['requested'][i,1:],b['requested'][i,1:]) and
            a['requested'][i,0]>b['requested'][i,0]>0,'first request')
        first_step=int(b['observations'][i,1])+1
    p=rows[k0];n=rows[k1]
    return dict(site=k1[1],surface=k1[2],model=k1[3],prior=k0[0],mode=k1[0],first_ms=i*20,
                step=first_step,changes=len(mask),old=p['strict_pair'],new=n['strict_pair'],
                old_ms=p['end_ms'],new_ms=n['end_ms'],old_bad=p['rebound'],new_bad=n['rebound'],
                old_frames=p['lost_frames'],new_frames=n['lost_frames'],old_nm=p['peak_nm'],new_nm=n['peak_nm'],
                old_min_deg=p['min_deg'],new_min_deg=n['min_deg'],old_sha=p['trace'],new_sha=n['trace'])


def main(src,original,cam,out,save=False):
    run.g.d.offline()
    old.locked(original,src,cam)
    maps=old.archive(src)
    catalog,uses=pairs(src,original,out)
    data=[[] for _ in range(6)]
    masks,rows={},{}
    for k,(root,r) in catalog.items():
        mode=k[0]
        require(load(root/'地图.json')[k[1]]==maps[k[1]],'map')
        if mode not in ('ramp','ease'):masks[k]=check_control(mode,root,r,maps)
        verify=bounded_check if mode.startswith('bounded') else old.score.verify_brake
        with patch.object(old.score,'verify_brake',verify):result=audit.physical(root,cam,maps,r,mode)
        row,_,_,_,segments,_=result
        timing(row,segments,root,r)
        rows[k]=row
        data[0].append(row)
        for tab,x in zip(data[1:],result[1:]):tab.extend(x)
        print(*k,'pass',row['strict_pair'],'lost',row['rebound'],row['lost_frames'],'early',row['early'],row['min_deg'],flush=True)
    pairs_table=[validate_pair(p,n,catalog,masks[n],rows) for p,n in uses]
    if save:
        for title,table in zip(['任务','到位','恢复','点检','切换','余量','对照'],[*data,pairs_table]):
            csv_out(out/(title+'.csv'),table)
    print('count',len(data[0]),len(pairs_table),[len(t) for t in data])


if __name__=='__main__':main(*map(Path,sys.argv[1:5]),save='--save' in sys.argv[5:])

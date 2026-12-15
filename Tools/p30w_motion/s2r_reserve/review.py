"""Independently check each new visual event, gate, action and archived task receipt."""
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from pathlib import Path
import sys
import numpy as np
from s2r_visibility import audit
from s2r_mission.branch import csv_out
from . import experiment as e,check_rgb,transfer
from .onset import physical
from .experiment import require,sha
from s2r_visibility.receipts import read

def pixels(file,start,frames,extended):
    with np.load(file) as z:rgb=z['rgb'];ticks,cams,initial,judged=z['clock'].T
    require(np.array_equal(ticks,np.repeat(start+np.arange(47)*100,2))
      and np.array_equal(cams,np.arange(94)%2) and rgb.shape==(94,54,96,3),'camera')
    r,g,b=rgb.transpose(3,0,1,2)
    baseline=np.where((r>=45).sum(axis=(1,2))<54*32,2,((r>165)&(g<94)&(b<94)).sum(axis=(1,2))>=9)
    proposal=np.array([check_rgb.edge(im,extended) for im in rgb])
    observed=np.where((baseline==0)&proposal,2,baseline)
    fid=(ticks+600)//100
    require(np.array_equal(baseline,initial) and np.array_equal(observed,judged)
        and np.array_equal(observed,frames[fid,cams+4]),'image inference')
    changes=np.flatnonzero(observed!=initial)
    i=int(fid[changes[0]]) if len(changes) else None
    return dict(edge_frames=len(changes),first_unknown_ns=int(frames[i,3]) if i is not None else None,
      first_unknown_stamp_ms=int(frames[i,1]) if i is not None else None)

def one(args):
    root,plan,model,key,arm=args
    stage=root/arm
    with patch.object(audit,'physical',physical), patch.object(audit,'pixels',lambda f,s,b,_a:pixels(f,s,b,arm=='gray')):
        rows,acks,photos,ticks=audit.audit((stage,plan,model,key,'mask'))
    row,=rows
    events=read(stage/(key+'-brake.json'))
    r=stage/row['source']
    targets=[]
    with np.load(r) as z:
        obs=z['observations']; mit=z['mit']; cmd=z['command']; plant=z['plant']; efforts=z['torques']
        body=np.vstack((z['warm'][-1],plant[:,:13]))
        idx=np.flatnonzero((obs[:,7]==1)&(obs[:,9]==0)&(abs(cmd).max(1)>1e-10))
        require(list(idx*20)==[t[0] for t in events],'brake eligibility')
        require((obs[idx,17]==0).all() and not z['requested'][idx].any(),'unauthorized')
        count=0
        for i,entry in zip(idx,events,strict=True):
            _,w,m,turn,*data=entry
            vel,raw,applied=np.asarray(data).reshape(3,4)
            require(w==(0 if arm=='prior' else 1) and m==abs(vel).mean() and turn==abs(cmd[i-1,2]),'rule')
            answer=np.sign(raw)*np.maximum(abs(raw)-w*np.where(vel*raw>0,abs(vel),0.),0.)
            require(np.array_equal(mit[i,-4:,1],applied) and np.allclose(answer,applied,rtol=0,atol=1e-12)
               and np.all(abs(applied)<=abs(raw)) and np.all(applied*raw>=0),'wheel decision')
            count+=int(not np.array_equal(raw,applied))
            for k in range(4):
                targets.append(dict(t=int(i)*20,wheel=k,coef=w,measured=vel[k],raw=raw[k],applied=applied[k]))
        i=row['deny_ms']
        row.update(eligible=len(idx),changed=count,brake_mm=None,max_tilt_deg=None,peak_nm=None,stable_from_deny_ms=None,
                   whole_peak_nm=float(efforts[:,0].max()),over60=int(efforts[:,2].sum()))
        if i is not None:
            i//=20
            window=body[i:i+101]
            require(len(window)==101,'short brake')
            tile=np.arccos(np.clip(1-2*(window[:,4]**2+window[:,5]**2),-1,1))
            row.update(brake_mm=float(np.linalg.norm(window[:,:2]-window[0,:2],axis=1).max()*1000),
               max_tilt_deg=float(np.degrees(tile.max())),peak_nm=float(efforts[i:i+100,0].max()),
               stable_from_deny_ms=row['stable_ms']-row['delay_ms'] if row['stable_ms'] is not None else None)
    row.update(source=str(r.relative_to(root)))
    groups=(rows,acks,photos,ticks,targets)
    for grp in groups:
        for d in grp:d.update(site=key,arm=arm)
    return groups

def pair(root,before,after):
    require(before['site']==after['site'] and before['start_ms']==after['start_ms'],'matched')
    movement=before['arm']=='prior'
    with np.load(root/before['source']) as a,np.load(root/after['source']) as b:
        n=min(len(a['mit']),len(b['mit']))
        diff=np.flatnonzero((a['mit'][:n]!=b['mit'][:n]).any((1,2)))
        t=int(diff[0]) if len(diff) else n
        same=before['trace']==after['trace']
        require(np.array_equal(a['warm'],b['warm']) and all(np.array_equal(a[k][:t],b[k][:t])
                 for k in ('plant','command','requested','torques','observations')),'unexpected prefix')
        if movement:
            require(before['deny_ms']==after['deny_ms'],'initial gate')
            if t<n:
                require(t*20>=after['deny_ms'] and np.array_equal(a['command'][t],b['command'][t]) and
                  np.array_equal(a['observations'][t],b['observations'][t]),'cause')
                change=a['mit'][t]-b['mit'][t]
                require(not change[:12].any() and not change[12:,[0,2,3,4,5]].any(),'unexpected actuator')
        elif t<n:
            require(after['first_unknown_ns'] and t*20_000_000>=after['first_unknown_ns'],'early veto')
        if t==n:require(same,'unexplained difference')
    return dict(site=before['site'],kind=before['kind'],first=before['arm'],second=after['arm'],
          identical=int(same),prefix_ms=t*20,complete0=before['strict'],complete1=after['strict'],
          clean0=before['clean'],clean1=after['clean'],overlap0=before['overlap_ms'],overlap1=after['overlap_ms'],
          mm0=before['fixed_mm'],mm1=after['fixed_mm'])

def all_runs(src,root,dest,n,stress=False):
    plan,model=(transfer.plan if stress else e.plan)(src)
    require(read(root/'验证前冻结.json')==plan,'design')
    records=read(root/'回执.json')
    for (site,arm),row in zip(plan['jobs'],records,strict=True):
        require((row['site'],row['arm'])==(site,arm) and row['brake']==sha(root/arm/(site+'-brake.json'))
            and row['result']==e.receipts.receipt(root/arm,site,'mask'),'inventory')
        if stress:require(row['physical']==[[.018]*4,[1.5]*4,[1.]*4,3.,1],'physics')
    with ProcessPoolExecutor(n) as pool:
        blocks=list(pool.map(one,[(root,plan,model,*j) for j in plan['jobs']]))
    dest.mkdir()
    for name,g in zip(('任务','回执','点检','过程','轮控'),zip(*blocks),strict=True):
        rows=[r for subset in g for r in subset]
        csv_out(dest/(name+'.csv'),rows)
        print(name,len(rows))
        if name=='任务':
            csv_out(dest/'前缀.csv',[pair(root,p,q) for p,q in zip(rows,rows[1:]) if p['site']==q['site']])
            for a in e.ARMS:
                group=[r for r in rows if r['arm']==a]
                print(a,len(group),sum(r['strict'] for r in group),sum(r['clean'] for r in group),
                    sum(r['overlap_ms']>0 for r in group),sum(r['empty_stop'] for r in group),
                    [r['site'] for r in group if not r['strict']])
if __name__=='__main__':all_runs(*map(Path,sys.argv[1:4]),int(sys.argv[4]),len(sys.argv)>5)

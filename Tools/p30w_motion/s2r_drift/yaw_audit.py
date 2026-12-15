"""Paired archive audit. Geometry and physical checks are read only, never governor inputs."""
from pathlib import Path
import sys,math
import numpy as np
from s2r_handoff.measure import settled
from s2r_dispatch.collate import read,csv_out
from . import yaw as y,yaw_select as select
from .yaw import require,load,sha,score,run,sim


def still(left,velocity,spin):
    # Include the exact left endpoint, even if the following 1000 substeps are quiet.
    return settled(np.maximum(velocity,np.hypot(*left[:,7:9].T)),
                   np.maximum(spin,np.linalg.norm(left[:,10:13],axis=1)))


def key(r):return tuple(r[k] for k in ('site','surface','model','rule','case'))


def location(out,r):
    return out/r['surface']/r['rule']/r['folder']


def physical(out,cam,maps,r,name):
    site,surface,model,rule,event=key(r)
    path=location(out,r)
    root=path/r['name']
    plan=maps[site]
    require(r['rule']=='ramp' and plan['hash']==r['map_sha']==run.g.footprint(plan['size'],plan['boxes']),'map')
    record=load(root/'review.json')
    tasks=list(map(list,sim.gc.plan(plan)[1]))
    require(tasks==record['tasks'] and r['n']==len(tasks) and record['layout']==site and
            record['model']==model and math.dist(tasks[-1][1],plan['start'])<1.e-8,'plan')
    require(r['meta']['angle']=={'F':0,'D':-1.25,'U':1.25,'W':0,'DW':-2.25,'SDW':-2.25}[surface]
            and r['meta']['strip']==(surface in ('W','DW','SDW')),'terrain')
    row,acks,rest,light,segments=score.score((out,cam,maps,r))
    ctx={k:row[k] for k in ('site','surface','model','rule','case')}
    ctx['arm']=name
    geo=[]
    for item in record['geometry']:
        t=item['ms'];ev=next(x for x in record['events'] if x['ms']==t)
        if 'RESUME' in ev['effects']:continue
        i=ev['requested']
        station,xy,h,inspect=tasks[i]
        z=item['result']
        require(item['goal']==[*xy,h],'goal')
        signed=ev['status'] in ('STEP_DONE','COMPLETED')
        deg=z.get('error_deg');pad=z.get('yaw_pad_deg')
        margin=5-deg-pad if deg is not None and pad is not None else None
        mm=z.get('error_m');pad_m=z.get('position_pad_m')
        pos=1000*(.08-mm-pad_m) if mm is not None and pad_m is not None else None
        if signed:require(margin>=0 and pos>=0 and z['safe_to_continue'],'margin')
        geo.append(dict(**ctx,ms=t,step=i+1,station=station+1,inspect=int(inspect),signed=int(signed),
              reason=z['reason'],estimate_deg=deg,pad_deg=pad,left_deg=margin,left_mm=pos))
    require(len(acks)==sum(v['signed'] for v in geo),'binding')
    for vals in (acks,rest,light,segments):
        for v in vals:v['arm']=name
    with np.load(root/'trace.npz') as z,np.load(path/'hold.npz') as h:
        q=np.vstack([z['warm'][-1],z['plant'][:,:13]])
        cmd=z['command'];req=z['requested'];ob=z['observations']
        v=h['peak_xy'][160:];w=h['peak_spin'][160:]
        stop=np.r_[False,still(q[:-1],v,w)]
        old=np.r_[False,settled(v,w)]
        bad=(v>.01)|(w>.05)
        breaks=0
        for seg in segments:
            a=seg['at_ms']//20;b=seg['end_ms']//20
            ix=np.flatnonzero(stop[a+25:b+1])+a+25
            first=int(ix[0]) if len(ix) else None
            again=np.flatnonzero(bad[first:b])+first if first is not None else np.array([],dtype=int)
            breaks+=int(len(again)>0)
            if len(again):require(not req[again].any() and not cmd[again].any(),'unexpected motion')
            seg.update(confirm_inclusive_ms=(first-a)*20 if first is not None else None,rebound=int(len(again)>0),
                     bad_frames=len(again),bad_permitted=int(ob[again,17].sum()))
        if row['review_ms'] is not None:
            j=int(row['review_ms'])//20
            require(not req[j:].any() and not ob[j:,17].any(),'post veto')
        require(old[-1]==row['final_stable'],'stop alignment')
        row.update(arm=name,full_final=int(stop[-1]),rebound=breaks,
             min_deg=min((v['left_deg'] for v in geo if v['left_deg'] is not None),default=None),
             min_mm=min((v['left_mm'] for v in geo if v['left_mm'] is not None),default=None),
             length_m=np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum(),
             strict_pair=int(stop[-1] and row['loss_ok' if event=='gpt' else 'strict']))
    return row,acks,rest,light,segments,geo


def compare(job):
    baseline,current,cam,maps,base,rec,arm,hist=job
    k=key(rec)
    require(k==key(base)==key(hist),'pair')
    old=physical(baseline,cam,maps,base,'prior')
    new=physical(current,cam,maps,rec,arm)
    p=old[0];n=new[0]
    require(hist['trace']==p['trace'] and all(int(hist[w])==p[w] for w in
        ('strict','loss_ok','returned','acks','resumes','started','over_steps','points','end_ms')),'old totals')
    l,mask,log=select.input_check(current,maps,rec,arm)
    change=np.flatnonzero(mask)
    first=int(change[0]) if len(change) else len(l)
    folder=location(current,rec)
    trace=location(baseline,base)/base['name']/'trace.npz'
    with np.load(trace) as a,np.load(folder/rec['name']/'trace.npz') as b:
        require(np.array_equal(a['warm'],b['warm']),'warm')
        for field in ('requested','command','mit','plant'):
            require(np.array_equal(a[field][:first],b[field][:first]),'prefix '+field)
            if not len(change):require(np.array_equal(a[field],b[field]),'no intervention')
        if len(change):
            require(np.array_equal(a['requested'][first,:2],b['requested'][first,:2]) and
                a['requested'][first,2]!=b['requested'][first,2],'first change')
        obs=b['observations'];requests=b['requested']
        shape_it=[]
        for i in change:
            px,py,h=obs[i,2:5]
            pose=[px,py,0.,math.cos(h/2),0.,0.,math.sin(h/2)]
            raw=y.BASE(pose,l[i,5:7],l[i,7],True)
            require(np.allclose(raw,l[i,10:13],atol=1.e-12,rtol=0),'raw')
            expect=y.adjust(pose,l[i,5:7],l[i,7],True,arm)
            require(np.allclose(expect,requests[i],rtol=0,atol=1.e-12),'causality')
            shape_it.append(dict(site=k[0],surface=k[1],model=k[2],case=k[4],step=int(obs[i,1])+1,
                 ms=i*20,along_mm=l[i,8]*1000,error_deg=math.degrees(l[i,9]),old_w=l[i,12],
                 now_w=l[i,15],delta_w=l[i,15]-l[i,12],permitted=int(obs[i,17])))
    group='new' if int(k[0][1:])>=85 else 'fault' if k[4]=='gpt' else 'extra' if k[1]=='SDW' else 'main'
    matched={z['step']:z for z in old[5] if z['signed']}
    common=[(matched[z['step']],z) for z in new[5] if z['signed'] and z['step'] in matched]
    delta=[b['left_deg']-a['left_deg'] for a,b in common]
    pair=dict(site=k[0],surface=k[1],model=k[2],case=k[4],group=group,fit=int(k in y.FIT),selected=arm,
        triggered=int(bool(len(change))),frames=len(change),first_ms=first*20 if len(change) else None,
        max_change_rad_s=abs(l[:,15]-l[:,12]).max(),area_rad=abs(l[:,15]-l[:,12]).sum()*.02,
        prior=p['strict_pair'],now=n['strict_pair'],lost=int(p['strict_pair'] and not n['strict_pair']),
        gained=int(n['strict_pair'] and not p['strict_pair']),prior_end=p['reason'],new_end=n['reason'],
        review_ms=n['review_ms'],prior_acks=p['acks'],new_acks=n['acks'],
        prior_min_deg=p['min_deg'],new_min_deg=n['min_deg'],shared=len(common),
        worse=sum(d< -1e-8 for d in delta),better=sum(d>1e-8 for d in delta),min_delta_deg=min(delta,default=None),
        prior_rebound=p['rebound'],new_rebound=n['rebound'],prior_ms=p['end_ms'],new_ms=n['end_ms'],
        prior_nm=p['peak_nm'],new_nm=n['peak_nm'],old_trace=p['trace'],new_trace=n['trace'])
    return old,new,pair,shape_it


def catalog(src):
    records={};old={}
    for path in [src,src/'新图']:
        for r in load(path/'运行.json'):
            if r['rule']=='ramp':
                require(key(r) not in records,'duplicate')
                records[key(r)]=(path,r)
        for row in read(path/'任务.csv'):
            if row['rule']=='ramp':old[key(row)]=row
    require(len(records)==len(old)==76,'manifest')
    return records,old


def jobs(src,cam,out):
    y.locked(out,src,cam)
    frozen=load(out/'迁移冻结.json');mode=frozen['candidate']
    require(sha(Path(select.__file__))==frozen['rules'] and sha(out/'选参.csv')==frozen['ranking'] and
         sha(out/'冻结.json')==frozen['prior'],'selection')
    records,old=catalog(src)
    maps=y.archive(src)
    inputs=[]
    for now,items in [(out/mode,y.FIT),(out/'迁移',y.grid())]:
        data=load(now/'运行.json')
        require([key(r) for r in data]==items and load(now/'地图.json')==maps,'coverage')
        for rec in data:
            path,base=records[key(rec)]
            inputs.append((path,now,cam,maps,base,rec,mode,old[key(rec)]))
    return inputs


def main(src,cam,out):
    inputs=jobs(src,cam,out)
    with y.ProcessPoolExecutor(6) as pool:full=list(pool.map(compare,inputs))
    pairs=[v[2] for v in full];changes=[entry for v in full for entry in v[3]]
    tables=[[arm[0] for item in full for arm in item[:2]]]+[
        [v for item in full for arm in item[:2] for v in arm[i]] for i in range(1,6)]+[pairs,changes]
    for name,table in zip(['任务','到位','恢复','点检','切换','余量','配对','逐拍修正'],tables,strict=True):
        print(name,len(table))
        csv_out(out/(name+'.csv'),table)
    for k in ('main','extra','new','fault'):
        g=[x for x in pairs if x['group']==k]
        print(k,len(g),{p:sum(x[p] for x in g) for p in ['prior','now','triggered','lost','gained','prior_rebound','new_rebound']})


if __name__=='__main__':main(*map(Path,sys.argv[1:]))

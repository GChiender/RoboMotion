"""Decompose endpoint base velocity relative to the four wheel centres.

Offline, after simulation. Plant state is never passed to the intervention.
"""
from pathlib import Path
import sys
import numpy as np
from .yaw_audit import run,sim,require,read,csv_out,pairs,old,audit,load,sha

mj=run.g.mj


def decompose(J,v,vi):
    hub=J@v
    spin=-J[:,3:6]@v[3:6]
    joints=-J[:,vi[:12]]@v[vi[:12]]
    wheels=-J[:,vi[12:]]@v[vi[12:]]
    return np.stack([hub,spin,joints,wheels])


def analyse(w,context,row,z,h):
    q=z['plant'];v=h['peak_xy'][160:]
    cp=h['clock'][160:]
    ids=[w.model.geom(f'{n}_foot_0').id for n in ('FL','FR','RL','RR')]
    jac=np.empty((4,3,w.model.nv))
    body=w.data; m=w.model
    a=int(row['at_ms'])//20; b=int(row['end_ms'])//20
    confirmed=a+int(row['confirm_inclusive_ms'])//20
    stop=min(confirmed+20,b)
    pre=max(1,a-40)
    show=min(b,confirmed+50)
    points=[]
    for tick in range(pre,show):
        state=q[tick]
        body.qpos[:7]=state[:7];body.qpos[w.qi]=state[13:29]
        body.qvel[:6]=state[7:13];body.qvel[w.vi]=state[29:]
        mj.mj_fwdPosition(m,body)
        for wheel,geom in enumerate(ids):
            mj.mj_jacGeom(m,body,jac[wheel],None,geom)
        parts=decompose(jac.mean(0),body.qvel,w.vi)*1000
        speed=np.linalg.norm(state[7:9])*1000
        require(np.max(abs(parts.sum(0)-1000*state[7:10]))<1e-8,'velocity decomposition')
        direction=state[7:9]/np.maximum(speed*.001,1.e-12)
        hub,rot,legs,rim=parts[:,:2]@direction
        require(abs(speed-(hub+rot+legs+rim))<1e-8 and abs(rim)<1.e-8,'projection')
        wheel=state[-4:]
        command=z['command'][tick]
        point=dict(**context,ms=(tick+1)*20,from_zero_ms=(tick+1-a)*20,
                from_confirm_ms=(tick+1-confirmed)*20,velocity_mm_s=speed,x=state[7]*1000,y=state[8]*1000,
                peak20_mm_s=v[tick]*1000,project_hub=hub,project_rot=rot,project_legs=legs,project_rim=rim,
                vx=command[0],vy=command[1],wz=command[2],requested_x=z['requested'][tick,0],
                min_load=z['forces'][tick+160].min(),mu_min=h['mu'][tick+160].min(),
                fl=wheel[0],fr=wheel[1],rl=wheel[2],rr=wheel[3],
                kp=z['mit'][tick,-1,3],kd=z['mit'][tick,-1,4],
                max_reference=abs(cp[tick,1:5]).max(),delta_reference=cp[tick,11],
                leg_change_rad_s=np.linalg.norm(state[29:41]),max_nm=z['torques'][tick,0])
        for key,val in zip(('hub','rotation','legs','rim'),parts,strict=True):
            point[key+'_x']=val[0];point[key+'_y']=val[1]
        points.append(point)
    group=points[confirmed-pre:stop-pre]
    require(len(group)==stop-confirmed and len(group)>0,'common window')
    largest=max(group,key=lambda p:p['velocity_mm_s'])
    on=points[a-pre-1]
    context.update(zero_ms=a*20,confirm_ms=confirmed*20,window_ms=20*len(group),
        max20_mm_s=max(g['peak20_mm_s'] for g in group),peak_at_ms=largest['ms'],
        max_sample_mm_s=largest['velocity_mm_s'],hub=largest['project_hub'],
        rotation=largest['project_rot'],legs=largest['project_legs'],rim=largest['project_rim'],
        fl=largest['fl'],fr=largest['fr'],rl=largest['rl'],rr=largest['rr'],
        kp=largest['kp'],kd=largest['kd'],max_angle=largest['max_reference'],
        min_load=min(g['min_load'] for g in group),min_mu=min(g['mu_min'] for g in group),
        end_speed_mm_s=on['velocity_mm_s'],max_early_mm_s=max(g['velocity_mm_s'] for g in points[a-pre:a-pre+25]),
        approach_200ms_mm_s=1000*np.mean([t['vx'] for t in points[a-pre-10:a-pre]]),
        initial_excursion_mm=1000*np.max(np.linalg.norm(q[a:a+25,:2]-q[a-1,:2],axis=1)))
    return context,points


def main(src,original,out):
    run.g.d.offline()
    maps=old.archive(src)
    catalog,uses=pairs(src,original,out)
    segments=read(out/'切换.csv')
    traces=[];summary=[];window=[]
    for scene in ('P84',):
        w,_=sim.gc.ramp(maps[scene],-2.25)
        for k,(root,r) in catalog.items():
            mode,site,surface,model=k
            if (site,surface)!=(scene,'DW'):continue
            f=audit.location(root,r)
            with np.load(f/r['name']/'trace.npz') as z,np.load(f/'hold.npz') as h:
                samples={t:z[t] for t in z.files}
                hold={t:h[t] for t in ('clock','mu','peak_xy')}
                for step in (13,14):
                    matches=[s for s in segments if (s['arm'],s['site'],s['surface'],s['model'],int(s['step']))==(*k,step)]
                    require(len(matches)==1,'single segment')
                    row,items=analyse(w,dict(mode=mode,model=model,step=step),matches[0],samples,hold)
                    traces.extend(items);summary.append(row)
                    print(mode,model,step,*[round(row[x],4) for x in ('window_ms','max20_mm_s','peak_at_ms','max_sample_mm_s','hub','rotation','legs','fl','fr','rl','rr','min_load','min_mu','end_speed_mm_s','max_early_mm_s')],flush=True)
    for k0,k1 in uses:
        def match(key):
            return [s for s in segments if (s['arm'],s['site'],s['surface'],s['model'])==key]
        a,b=match(k0),match(k1)
        require([x['step'] for x in a]==[y['step'] for y in b],'step mismatch')
        f,g=[audit.location(*catalog[k]) for k in (k0,k1)]
        with np.load(f/'hold.npz') as x,np.load(g/'hold.npz') as y:
            vx,vy=x['peak_xy'][160:],y['peak_xy'][160:]
            wx,wy=x['peak_spin'][160:],y['peak_spin'][160:]
            for i,(rx,ry) in enumerate(zip(a,b,strict=True)):
                r0,r1=[(int(s['at_ms'])+int(s['confirm_inclusive_ms']))//20 for s in (rx,ry)]
                n=min(int(rx['end_ms'])//20-r0,int(ry['end_ms'])//20-r1)
                require(n>0,'empty paired dwell')
                old_bad=(vx[r0:r0+n]>.01)|(wx[r0:r0+n]>.05)
                new_bad=(vy[r1:r1+n]>.01)|(wy[r1:r1+n]>.05)
                window.append(dict(arm=k1[0],site=k1[1],surface=k1[2],model=k1[3],segment=i+1,step=rx['step'],
                    duration_ms=20*n,prior_at=r0*20,new_at=r1*20,prior_bad=int(old_bad.sum()),new_bad=int(new_bad.sum()),
                    prior_peak_mm_s=1000*vx[r0:r0+n].max(),new_peak_mm_s=1000*vy[r1:r1+n].max()))
    for name,rows in (('分解',summary),('逐拍',traces),('同窗',window)):
        csv_out(out/(name+'.csv'),rows)





def leg_projection(J,v,vi,direction):
    return -1000*(direction@J[:2,vi[:12]])*v[vi[:12]]


def legs(src,original,out):
    run.g.d.offline()
    catalog,_=pairs(src,original,out)
    w,_=sim.gc.ramp(old.archive(src)['P84'],-2.25)
    m=w.model; d=w.data
    ids=[w.model.geom(f'{n}_foot_0').id for n in ('FL','FR','RL','RR')]
    jac=np.empty((4,3,m.nv))
    items=[]
    for row in read(out/'分解.csv'):
        mode,model,step=row['mode'],row['model'],int(row['step'])
        root,r=catalog[mode,'P84','DW',model]
        path=audit.location(root,r)/r['name']/'trace.npz'
        require(sha(path)==r['npz'],'changed file')
        with np.load(path) as z:
            a=int(row['confirm_ms'])//20;b=a+int(row['window_ms'])//20
            k=int(row['peak_at_ms'])//20-1
            state=z['plant'][k]
            d.qpos[:7]=state[:7];d.qpos[w.qi]=state[13:29]
            d.qvel[:6]=state[7:13];d.qvel[w.vi]=state[29:]
            mj.mj_fwdPosition(m,d)
            for wheel,geom in enumerate(ids):mj.mj_jacGeom(m,d,jac[wheel],None,geom)
            direction=state[7:9]/np.linalg.norm(state[7:9])
            contrib=leg_projection(jac.mean(0),d.qvel,w.vi,direction)
            require(abs(contrib.sum()-float(row['legs']))<1.e-8,'leg assignment')
            require(not z['command'][a:b].any() and not z['requested'][a:b].any(),'unexpected command')
            span=np.ptp(z['mit'][a:b,:12,0],axis=0)
            joint=np.ptp(z['plant'][a:b,13:25],axis=0)
            for i,axis in enumerate(z['axis'][:12]):
                items.append(dict(mode=mode,model=model,step=step,at_ms=row['peak_at_ms'],window_ms=row['window_ms'],
                        axis=axis,dq_rad_s=state[29+i],target_ptp_rad=span[i],measured_ptp_rad=joint[i],
                        projected_mm_s=contrib[i]))
            if model=='sr9':print(mode,step,'hip thigh calf',contrib.reshape(3,4).sum(1),'max span',max(span))
    csv_out(out/'腿轴.csv',items)


if __name__=='__main__':(legs if '--axes' in sys.argv else main)(*map(Path,sys.argv[1:4]))

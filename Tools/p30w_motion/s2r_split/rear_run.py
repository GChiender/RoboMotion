"""Counterfactual open-loop replay only. Do not advance or modify the original simulation."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
import numpy as np
import sys,json
from s2r_interleave.repeat_sim import (Room,marker,check,write,scene_view,quantize,
                           rows,digest,raw_change)
from s2r_lighting.scene import LENS
from s2r_jointloop.sight import interpret
from s2r_blind.observe import classify
from .rear import mean2,mean4,reference2,reference4
from .rear_guard import summarize,repeat_span,timing
from .rear_sight import geometry,describe
from .rear_source import HERE,archives,PRECEDENT
from .rear_faults import keys,challenges

def inspect_image(im):
    p=Image.fromarray(im)
    raw=interpret(p)
    r,g,b=im.transpose(2,0,1)
    return raw,classify(p,raw),int(np.count_nonzero((r>165)&(g<94)&(b<94)))

def generation(scale,room,ex,points,previous):
    frames=[];table=[]
    render={1:Room.frame,2:mean2,4:mean4}[scale]
    for j,(r,foreground,old) in enumerate(zip(ex,points,previous)):
        side=j%2;pose=r[6:]
        check(r[2]==side,'camera order')
        im=render(room,pose,side,foreground)
        baseline=old if scale==1 else {2:reference2,4:reference4}[scale](room,pose,side,foreground)
        check(np.array_equal(im,baseline),f'render mismatch {scale} {j}')
        raw,vote,red=inspect_image(im)
        if scale==1:check((raw,vote)==(r[4],r[5]),'baseline observation')
        table.append(dict(scale=scale,side=side,sequence=int(r[0]),serial=int(r[0])-1,
                     stamp_ns=int(r[3]),callback_ms=int(r[1]),has_target=int(foreground is not None),
                     red=red,initial=raw,vote=vote,vote_before=int(r[5]),changed_vote=int(vote!=r[5]),
                     changed_pixels=int(np.any(im!=frames[-2],axis=2).sum()) if len(frames)>1 else None,
                     sha256=sha256(im).hexdigest()))
        frames.append(im)
    return np.array(frames).reshape(-1,2,54,96,3),table

def field(room,ex,rgb,points,a,b):
    rows=[]
    for k in range(a-1,b+3):
        for side in [0,1]:
            i=2*k+side
            r=ex[i];pose=r[6:]
            pic,detail=geometry(room,pose,side,points[i])
            check(np.array_equal(pic,rgb[i]),'geometry changed the archive')
            w,x,y,z=pose[3:]
            yaw=float(np.degrees(np.arctan2((1-2*side)*2*(x*y+w*z),(1-2*side)*(1-2*(y*y+z*z)))))
            f,kappa,offset=LENS[side]
            def fov(width):
                i=width*.5/f
                return float(2*np.degrees(np.arctan2(i,1+kappa*i*i)))
            rows.append(dict(serial=int(r[0])-1,side=side,stamp_ns=int(r[3]),
                       body_x=pose[0],body_y=pose[1],body_z=pose[2],
                       view_yaw_deg=yaw,axis_hfov_deg=fov(96),axis_vfov_deg=fov(54),
                       offset_m=offset,**describe(detail)))
    return rows

def metrics(ex,records,a,b,rgb,room,points):
    ids=2*np.arange(a,b+1)+1
    q=ex[ids,6:]
    pre=np.stack([scene_view(room,ex[i,6:],1,points[i],1) for i in ids])
    check(np.array_equal(quantize(pre),rgb[ids]),'rounding result')
    margin=np.abs(pre-np.floor(pre)-.5)
    travel=np.linalg.norm(q[-1,:3]-q[0,:3])*1e3
    angle=2*np.degrees(np.arccos(np.clip(abs(q[0,3:]@q[-1,3:]),0.,1.)))
    elapsed,serial,moving=timing(records,b-2,b)
    check(int(records[b,7])==moving,'motion criterion')
    delta=records[b]-records[b-2]
    return dict(trigger_serial=serial,trigger_ms=int(records[b,0]),
              first_ms=int(records[a,0]),third_ms=int(records[a+2,0]),
              final_three_receipt_ms=elapsed,final_three_pose_ms=delta[2],
              final_three_speed_mps=float(1e3*np.linalg.norm(delta[3:5])/delta[2]),
              final_three_turn_radps=float(1e3*abs(delta[5])/delta[2]),
              image_time_span_ms=(ex[ids[-1],3]-ex[ids[0],3])/1e6,
              exposure_xyz_mm=float(travel),exposure_xy_mm=float(np.linalg.norm(q[-1,:2]-q[0,:2])*1e3),
              exposure_dz_mm=float((q[-1,2]-q[0,2])*1e3),exposure_rotation_deg=float(angle),
              unique_q=len(np.unique(q,axis=0)),pre_intervals_changed=raw_change(pre),
              rounded_intervals_changed=raw_change(rgb[ids]),
              pre_max_range=float(np.ptp(pre,axis=0).max()),pre_mean_range=float(np.ptp(pre,axis=0).mean()),
              closest_half_step=float(margin.min()),rear_age_ms=float(records[b,0]-ex[ids[-1],3]/1e6))

def replay(folder):
    (records,ex,pairs,rgb,scene,cfg,command,request,obs,prior,cross,sources)=archives()
    room=Room(scene)
    points=[marker(cfg,r[3]) for r in ex]
    b=int(np.flatnonzero(records[:,11])[0]);a=b-5
    n=len(records)
    check(int(prior['fault_ms'])==records[b,0] and int(prior['side'])==2 and int(prior['period'])==1,
          'recorded event')
    num=metrics(ex,records,a,b,rgb,room,points)
    num.update(scene=scene['name'],size=scene['size'],boxes=len(scene['boxes']),power=room.power,
               target_end_ms=cfg['reference']+1440,prior_motion_stop_ms=int(cross['body_stop_ms']),
               prior_command_stop_ms=int(cross['cmd_stop_ms']),prior_clear_ms=float(cross['last_exit_ms']),
               first_all_zero_command_ms=20*(int(np.where(np.any(command!=0,axis=1))[0][-1])+1),
               first_all_zero_request_ms=20*(int(np.where(np.any(request!=0,axis=1))[0][-1])+1),
               conservative_age_ms=float(obs[int(records[b,0])//20,16]),
               pairs=len(pairs),received=n,pending=len(pairs)-n,
               calendar='isolated',motion_allowed=False,closed_loop=False,synthetic=True)
    visible=field(room,ex,rgb,points,a,b)
    samples=[];result=[];chain=[];injected=[]
    for scale,render in [(1,Room.frame),(2,mean2),(4,mean4)]:
        frames,table=generation(scale,room,ex,points,rgb)
        samples.extend(table)
        signals=keys(frames[:n])
        status=summarize(records,signals)
        if scale==1:
            check(np.array_equal(status,records[:,6:]),'original monitor')
            left,right=repeat_span([v[1] for v in signals],b)
            check(left==a and right==b+1,'event bounds')
            num.update(equal_serial_first=int(records[left,1]),equal_serial_last=int(records[right,1]),
                     next_new_image_ms=int(records[right+1,0]),equal_frames=right-left+1,
                     full_repeat_exposure_span_ms=(pairs[right,2]-pairs[left,2])/1e6)
        alerts=np.flatnonzero(status[:,5])
        hits=np.flatnonzero(np.array([item['vote'] for item in table[:2*n]]))
        check(len(hits)>0,'no targets')
        diff=frames[a+1:b+1,1]!=frames[a:b,1]
        intervals=np.any(diff,axis=3).sum(axis=(1,2))
        result.append(dict(scale=scale,rays_per_pixel=scale*scale,pixels_verified=len(ex),
                   archived_window_changed=int((intervals>0).sum()),
                   archived_window_distinct=len(set(p[1] for p in signals[a:b+1])),
                   sites_changed=int(np.any(diff,axis=(0,3)).sum()),
                   max_run=max(repeat_span([v[1] for v in signals],k)[1]-k+1 for k in range(n)),
                   front_triples=int(((status[:,0]&1)>0).sum()),rear_triples=int(((status[:,0]&2)>0).sum()),
                   first_alarm_ms=int(records[alerts[0],0]) if len(alerts) else None,
                   raw_changes=sum(int(x['initial']!=r[4]) for x,r in zip(table,ex)),
                   vote_changes=sum(x['changed_vote'] for x in table),positive_votes=len(hits),
                   first_positive_ms=int(records[hits[0]//2,0]),last_positive_ms=int(records[hits[-1]//2,0])))
        def static():
            return np.stack([render(room,ex[2*a+1,6:],1,points[2*a+1]) for _ in range(7)])
        injected.extend(challenges(scale,frames[:n],records,static))
        for k,(row,flags) in enumerate(zip(records,status)):
            trip,moving,front,rear,armed,alarm,denied=map(int,flags)
            chain.append(dict(scale=scale,serial=int(row[1]),seq=int(pairs[k,0]),
                     front_ns=int(pairs[k,1]),rear_ns=int(pairs[k,2]),commit_ns=int(pairs[k,4]),
                     receipt_ms=int(row[0]),sample_ms=int(row[2]),odom_x=row[3],odom_y=row[4],angle=row[5],
                     front_changed=table[2*k]['changed_pixels'],rear_changed=table[2*k+1]['changed_pixels'],
                     triple=trip,moving=moving,front_period=front,rear_period=rear,armed=armed,
                     alarm=alarm,denied=denied))
        print(result[-1],flush=True)
    past=rows(PRECEDENT)
    check(len(past)==28,'legacy evidence')
    for name,table in [('判据',result),('图像',samples),('交付',chain),('视野',visible),('注入',injected),
                     ('输入',sources),('旁证',[{k:r[k] for k in ('arm','site','camera','span_ms','mean_2x','mean_4x')} for r in past])]:
        write(folder/(name+'.csv'),table)
    with (folder/'指标.json').open('x') as out:
        json.dump(num,out,ensure_ascii=False,allow_nan=False,indent=2)
        out.write('\n')

if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='verify':
        with TemporaryDirectory() as d:
            replay(Path(d))
            files=list(Path(d).iterdir())
            check(len(files)==8,'table count')
            for f in files:check(digest(f)==digest(HERE/'正式'/f.name),f.name)
        print('MATCH 7 CSV + 1 JSON')
    else:replay(Path(arg))

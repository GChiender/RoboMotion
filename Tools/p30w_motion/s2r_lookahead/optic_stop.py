"""D archive telemetry only, paired camera clocks and post-command window diagnostics."""
from pathlib import Path
import json
import numpy as np
from s2r_rgb.inputs import MS,jsonl,sha,require
from s2r_rgb import fresh
from .optic_pixels import all_frames,VISION

MOTHER=VISION.parent/'备份/全场母源.npz'
ACT=fresh.RAW/'动作目录.json'
MOTHER_SHA='fe7e07b83c778f34dc595aca6110cf9f634051732aecec8b56cf3f40cf7e87f3'
ACT_SHA='b7641b845eb992270213c2937912b67044c118f493a1cb3514001b7d53f28eb6'


def trailing(board,rx,values,lo,hi,limit,cap):
    """No later source or host event. Include one predecessor for coverage at the left edge."""
    a=int(board.searchsorted(lo,'right'))-1
    b=int(min(board.searchsorted(hi,'right'),rx.searchsorted(limit,'right')))
    if a<0 or b<=a:return None,False
    ok=hi-board[b-1]<=cap and np.diff(board[a:b]).max(initial=0)<=cap
    return float(values[a:b].max()),bool(ok)


def span(rows,k,cap=150*MS):
    start=last=None
    best=0
    for q in rows:
        if not q[k]:
            start=last=None
            continue
        if not last or q['seq']!=last['seq']+1 or not 0<q['board_ns']-last['board_ns']<=cap:
            start=q['board_ns']
        best=max(best,q['board_ns']-start)
        last=q
    return round(best/MS,3)


def inspect(root):
    require(sha(MOTHER)==MOTHER_SHA and sha(ACT)==ACT_SHA,'telemetry')
    p=np.load(MOTHER,allow_pickle=False)
    names=p['joint_names'].tolist()
    wheels=[i for i,q in enumerate(names) if q.endswith('_foot_joint')]
    require(wheels==[3,7,11,15] and p['imu_fields'].tolist()[3:6]==['wx','wy','wz'],'axes')
    imu=(p['raw_imu_send_ns'],p['raw_imu_mono_ns'],np.linalg.norm(p['raw_imu'][:,3:6],axis=1))
    state=(p['send_ns'],p['mono_ns'],np.max(abs(p['dq'][:,wheels]),axis=1))
    cmd=(p['raw_cmd_send_ns'],p['raw_cmd_mono_ns'],np.max(abs(p['raw_cmd']),axis=1))
    for t,h,v in (imu,state,cmd):
        require(np.all(np.diff(t)>0) and np.all(np.diff(h)>0) and np.isfinite(v).all(),'clock')
    edges=np.flatnonzero(np.diff(np.r_[0,(cmd[2]!=0).astype(int),0])).reshape(-1,2)
    actions=[(a['name'],v['board_ns']) for a in json.loads(ACT.read_bytes()) for v in a['command_intervals']]
    require(len(edges)==len(actions)==10 and all([int(cmd[0][i]),int(cmd[0][j])]==z for (i,j),(_,z) in
                zip(edges,actions,strict=True)),'return windows')
    times=[(int(cmd[0][j]),int(cmd[0][edges[k+1,0]]) if k+1<len(edges) else int(cmd[0][-1]))
            for k,(i,j) in enumerate(edges)]
    pixels={(q['camera'],q['seq']):q for q in jsonl(root/'画面特征.jsonl')}
    frames,output=all_frames()
    results=[]
    for i,r in enumerate(output):
        pair=frames[2*i:2*i+2]
        lo,hi=sorted(q['board_ns'] for q in pair)
        latest=max(q['host_ns'] for q in pair)
        g,gok=trailing(*imu,lo-500*MS,hi,latest,10*MS)
        speed,sok=trailing(*state,lo-500*MS,hi,latest,4*MS)
        motion,mok=trailing(*cmd,lo-500*MS,hi,latest,50*MS)
        data=dict(seq=i,board_ns=lo,skew_ms=(hi-lo)/MS,host_ns=latest)
        for f,v in zip(pair,r['views'],strict=True):
            cam=f['camera']
            px=pixels[cam,i]
            require(px['digest']==f['sha256']==v['sha256'] and f['seq']==i==r['seq'] and cam==v['camera'],'D identity')
            link=f['refs']['imu']
            if link['status']=='ok':
                pos=imu[0].searchsorted(link['stamp_ns'])
                require(imu[0][pos]==link['stamp_ns']<=f['board_ns'] and
                        imu[1][pos]==link['host_ns']<=f['host_ns'],'IMU binding')
                data[cam+'_imu_ns']=int(imu[0][pos])
            else:data[cam+'_imu_ns']=None
            for k in ('mean','edge','change','digest','center_sd','obstructed','repeat'):data[cam+'_'+k]=px[k]
            data[cam+'_alarm']=int(v['alarm'])
        require(r['received_ns']==latest and r['ready_ns']>=latest,'GPU mapping')
        age=(r['age_ns']+r['conversion_ns'])/MS
        fresh_pair=(r['strict_links'] and not r['invalid'] and hi-lo<=10*MS and 0<=age<=230)
        win=next((k+1 for k,(a,b) in enumerate(times) if a<=lo and hi<b),0)
        quiet=bool(win and gok and sok and mok and motion==0 and g<=.05 and speed<=.1)
        blank=not (r['alarm'] or r['people_risk'] or r['early'])
        ok_rgb=not any(data[cam+'_'+k] for cam in fresh.CAMS for k in ('obstructed','repeat'))
        data.update(window=win,after_zero_ms=(lo-times[win-1][0])/MS if win else None,
                    max_gyro=g,max_wheel=speed,max_abs_cmd=motion,motion_links=int(gok and mok and sok),
                    quiet=int(quiet),age_ms=age,valid=int(fresh_pair),alarm=int(r['alarm']),person=int(r['people_risk']),
                    early=int(bool(r['early'])),rgb_quality=int(ok_rgb),no_warning=int(blank),quiet_no_warning=int(quiet and blank),
                    candidate=int(quiet and blank and fresh_pair and ok_rgb))
        results.append(data)
    groups=[]
    for k,((a,b),(name,_)) in enumerate(zip(times,actions,strict=True),1):
        q=[r for r in results if r['window']==k]
        groups.append(dict(window=k,name=name,zero_ns=a,until_ns=b,duration_ms=round((b-a)/MS,3),pairs=len(q),
            first_quiet_ms=next((s['after_zero_ms'] for s in q if s['quiet']),None),quiet_pairs=sum(s['quiet'] for s in q),
            quiet_ms=span(q,'quiet'),quiet_warning=sum(s['quiet'] and not s['no_warning'] for s in q),
            quiet_person=sum(s['quiet'] and s['person'] for s in q),
            no_warning_ms=span(q,'quiet_no_warning'),candidate_pairs=sum(s['candidate'] for s in q),
            candidate_ms=span(q,'candidate')))
    return results,groups

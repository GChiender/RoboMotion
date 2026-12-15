"""Independent chain of published events. Identity only by original clocks and payload."""
import gzip,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
import joint_response as jr
from s2r_clock.edge import TARGET,STATE,table,write,D as LONG
from s2r_station.timing_math import pulses,bounds,earlier_leg,response
from s2r_station.timing_audit import hand
from s2r_passage import ground_raw as g
from s2r_lighting import motion_run as light
from s2r_camloop.boot_source import cameras,SETS
from s2r_hipphase.source import sha,read,require
from s2r_transfer.sessions import decode,BASE,NAMES,SOURCES
from .clock_b import lateral,PINS
from .clock_math import MS
from .clock_chain import lag_range,runs,fresh,bracket
from .clock_scan import ROOT,HERE
OLD=ROOT/'unit_tests/task_p30w_s2r_prefix/edge/正式/时延.csv'
PULSE=ROOT/'unit_tests/task_p30w_s2r_station/timing/正式/脉冲.csv'
WHEELS=np.arange(3,16,4)

def signed(f,pins):
    pins[str(f.relative_to(BASE))]=sha(f)
    return f

def reader(key,pins):
    r=g.source(key)
    if key=='D':
        _,frames,t,v=light.data()
        for f,h in light.PINS.items():
            if f.is_relative_to(BASE):signed(f,pins)
        signed(g.PAD,pins)
        path=light.SOURCE
        video={cam:np.array([(z['board_ns'],z['host_ns'],z['seq']) for z in frames if z['camera']==cam],
                            dtype='i8') for cam in light.CAMS}
        pad=[json.loads(b) for b in light.PAD.read_text().splitlines()]
        r['pad_t'],r['pad'],r['pad_host']=t['pad'],v['pad'],np.array([z['ns'] for z in pad])
        with np.load(path) as z:r['cmd_mono_ns']=z['raw_cmd_mono_ns']
    else:
        action=g.C/'自动补录'/g.FILES[key]
        trial=json.loads(signed(action/'trial.json',pins).read_text())
        require(trial['execution_status']=='aborted' and trial['capture_id']==SOURCES['C'][1],'C status')
        path=g.INPUT/(g.FILES[key]+'.npz')
        data=action/'data'
        def get(file):return list(map(json.loads,gzip.decompress(signed(data/file,pins).read_bytes()).splitlines()))
        pairs=[]
        for z in get('arbitrated_se2.jsonl.gz'):
            b,x=decode('cmd',bytes.fromhex(z['wire_hex']))
            pairs.append((b,x,z['host_mono_ns']))
        ct,c,h=map(np.array,zip(*pairs))
        pos=r['cmd_t'].searchsorted(ct)
        require(np.array_equal(ct,r['cmd_t'][pos]) and np.array_equal(c,r['cmd'][pos]),'arbiter')
        r['cmd_t'],r['cmd'],r['cmd_mono_ns']=ct,c,h
        frames=get('逐帧IMU.jsonl.gz')
        video={cam:np.array([(z['board_unix_ns'],z['host_rx_mono_ns'],z['sequence']) for z in frames if z['camera']==cam],
                            dtype='i8') for cam in light.CAMS}
        events=list(map(json.loads,signed(action/'commands.jsonl',pins).read_text().splitlines()))
        sent=next(z for z in events if z['event']=='sent' and z['yaw'])
        prior=next(z for z in events if z['event']=='send_attempt' and z['seq']==sent['seq'])
        r['sdk_attempt'],r['sdk_sent']=prior['host_mono_ns'],sent['host_mono_ns']
        require(prior['yaw']==sent['yaw']==c[pulses(c)[0][0],2],'SDK sign')
    with np.load(signed(path,pins)) as z:
        for field in ['tau','mono_ns','raw_target_mono_ns','raw_imu_mono_ns','state_num','err_num']:r[field]=z[field]
    return r,video

def pad_rows(r,rows):
    t,y,h=r['cmd_t'],r['cmd'],r['cmd_mono_ns']
    p,x,j=r['pad_t'],r['pad'],r['pad_host']
    d,info=hand(dict(cmd=(t,h,y),pad=(p,j,x)))
    require(info['covered']==7663 and len(d)==52,'pad coverage')
    active=(t>=p[0])&(t<=p[-1])
    lo,hi=lag_range(p,x,t[active],y[active])
    for shift in (lo,hi,hi+1):
        q=t[active]
        k=p.searchsorted(q-shift,'right')-1
        require(k.min()>=0,'censor')
        misses=np.any(x[k]!=y[active],axis=1).sum()
        require(bool(misses)==(shift>hi),'constant lag')
        rows['固定保持'].append(dict(offset_ns=shift,matched=len(k)-misses,failed=misses))
    for idx,row in d.items():
        first=p.searchsorted(row['pad_ns'])
        last=np.searchsorted(runs(x),first,'right')
        bound=runs(x)[last] if last<len(runs(x)) else None
        counts=((t>=p[first])&(t<(p[bound] if bound else p[-1]))).sum()
        rows['手柄'].append(dict(**row,cmd_publications=counts,pad_publications=(bound or len(p))-first,
             closed=int(bound is not None)))
    return d

def axis_rows(key,r,k,rows):
    mt,m=r['raw_target_send_ns'],r['raw_target']
    jt=r['send_ns']
    at=int(mt[k])
    t0,t1=at-100*MS,at+100*MS
    im=slice(*mt.searchsorted([t0,t1])); ix=slice(*jt.searchsorted([t0,t1]))
    jt=jt[ix]
    jv=np.stack([r[f][ix] for f in ('q','dq','tau')],axis=2)
    t,m=mt[im],m[im]
    j=t.searchsorted(at)
    axes=(m[j,:,:6]!=m[j-1,:,:6])
    event={'changes':[dict(joint=NAMES[a],field=TARGET[f],send_ns=at) for a,f in zip(*np.where(axes))]}
    w=dict(joint_names=NAMES,state_fields=STATE,target_fields=TARGET,target=m,target_send_ns=t,
           send_ns=jt,q=jv[:,:,0],dq=jv[:,:,1],err_num=r['err_num'][ix],state_num=r['state_num'][ix])
    hits={v['joint']:v['real'] for v in jr.estimate_response(w,event)['joints']}
    cmd_host=r['raw_target_mono_ns'][k]
    host=r['mono_ns'][ix]
    pos=jt.searchsorted(at)
    left=jt.searchsorted(at-30*MS)
    first=[]
    for a,n in enumerate(NAMES):
        info=hits.get(n,{'status':'unchanged'})
        status=info['status']
        lo,hi=info.get('interval_ms') or (None,None)
        v=jv[:,a]
        base=np.median(v[left:pos,1])
        e=jr._effort(m[:,a,:6],v[pos-1,0],base)
        step=e[j]-e[j-1]
        future=jr._command_stop(m[:,a,:6],t,j,e) if abs(step)>1e-9 else None
        competing=(np.abs(np.diff(e[:j]))>1.e-9)&(t[1:j]>=at-30*MS)
        reason='prior' if status=='ambiguous_command' and competing.any() else 'next' if status=='ambiguous_command' else status
        span=v[(jt>=at-30*MS)&(jt<at+30*MS)]
        probe=dict(event=key,axis=n,mit_ns=at,status=status,reason=reason,channel=info.get('channel'),
             changes=int(axes.any(axis=1).sum()),first_ns=info.get('first_feedback_ns'),confirm_ns=info.get('confirmation_ns'),
             lo_ms=lo,hi_ms=hi,next_ms=(future-at)/MS if future else None,
             threshold=info.get('dq_threshold_rad_s'),base=base,step_nm=step,prior=competing.sum(),
             pairs=len(span)-1,equal3=(span[1:]==span[:-1]).all(1).sum(),equal_v=(span[1:,1]==span[:-1,1]).sum(),
             distinct_ms=None,fresh_ms=None,distinct_host_ms=None,first_host_ms=None)
        if status=='estimated':
            start=jt.searchsorted(info['first_feedback_ns'])
            end=jt.searchsorted(future) if future else len(jt)
            require(jt[start+2]==info['confirmation_ns'] and start+2<end,'raw evidence')
            probe['first_host_ms']=(host[start]-cmd_host)/MS
            if info['channel']=='dq':
                y=(v[:,1]-base)*np.sign(step)
                for field,signal in [('distinct_ms',v),('fresh_ms',v[:,1:2])]:
                    confirm=fresh(signal,y,start,end,info['dq_threshold_rad_s'])
                    if confirm is not None:
                        probe[field]=(jt[confirm]-at)/MS
                        if field=='distinct_ms':probe['distinct_host_ms']=(host[confirm]-cmd_host)/MS
                first.append((jt[start],host[start],n))
        rows['轴窗'].append(probe)
    return min(first) if first else None

def gap_rows(event,r,start,end,rows):
    for kind,t,h,limit in [('imu','raw_imu_send_ns','raw_imu_mono_ns',10),('feedback','send_ns','mono_ns',4),
                         ('mit','raw_target_send_ns','raw_target_mono_ns',4),('cmd','cmd_t','cmd_mono_ns',50)]:
        a,b=r[t].searchsorted([start-500*MS,end+200*MS])
        require(0<a<b<len(r[t]),'support')
        td,hd=np.diff(r[t][a-1:b+1]),np.diff(r[h][a-1:b+1])
        require(td.min()>0 and hd.min()>=0,'order')
        rows['质量'].append(dict(event=event,lane=kind,n=b-a,board_ms=td.max()/MS,host_ms=hd.max()/MS,
                 board_bad=(td>limit*MS).sum(),host_bad=(hd>(100 if kind=='cmd' else 20)*MS).sum()))

def frame(rows,key,cameras,events):
    for name,ts in cameras.items():
        a,h,n=ts.T
        require((np.diff(a)>0).all(),'frames')
        for shift in (0,11):
            t=a+shift*MS
            for event,(stamp,host) in events.items():
                ix=bracket(t,stamp)
                if not ix:continue
                i,j=ix
                rows['可见时刻'].append(dict(event=key,cam=name,shift=shift,point=event,stamp_ns=stamp,
                    prev=int(n[i]),seq=int(n[j]),width_ms=(a[j]-a[i])/MS,left_ms=(t[i]-stamp)/MS,
                    right_ms=(t[j]-stamp)/MS,arrive_ms=(h[j]-host)/MS,first_frame_ns=int(a[j]),
                    between=np.sum((t>=events['SE2'][0])&(t<stamp))))

def analyse(batch,r,video,rows):
    t,c,ct=r['cmd_t'],r['cmd'],r['cmd_mono_ns']
    mt,m,mh=r['raw_target_send_ns'],r['raw_target'],r['raw_target_mono_ns']
    jt,dq=r['send_ns'],r['dq']
    it,w=r['raw_imu_send_ns'],r['raw_imu'][:,3:6]
    pad=pad_rows(r,rows) if batch=='D' else {}
    parts=pulses(c)
    require(len(parts)==(10 if batch=='D' else 8 if batch=='B' else 1),'population')
    for ordinal,(i,j) in enumerate(parts,1):
        key=(LONG[ordinal-7] if ordinal>=7 else 'D%02d'%ordinal) if batch=='D' else ('B%02d'%ordinal if batch=='B' else batch)
        start,end=t[i],t[j]
        gap_rows(key,r,start,end,rows)
        points={'SE2':(start,ct[i])}
        z=dict(event=key,on=start,off=end,duration_ms=(end-start)/MS,
             kind='yaw' if np.any(c[i:j,2]) else 'mixed' if np.any(c[i:j,1]) and np.any(c[i:j,0]) else 'x' if np.any(c[i:j,0]) else 'y',
             peak_x=np.abs(c[i:j,0]).max(),peak_y=np.abs(c[i:j,1]).max(),peak_yaw=np.abs(c[i:j,2]).max(),
             publications=j-i,request_to_se2_ms=None,sdk_to_echo_ms=None,
             wheel_prior=m[mt.searchsorted(start)-1,3,4],pad_board=None,pad_to_enter_ms=None)
        if i in pad:
            edge=pad[i]
            p=edge['pad_ns']
            z.update(request_to_se2_ms=edge['first_ms'],pad_board=p)
            points['pad']=(p,r['pad_host'][r['pad_t'].searchsorted(p)])
        if 'sdk_sent' in r:
            z.update(sdk_to_echo_ms=(ct[i]-r['sdk_sent'])/MS,
                     attempt_to_echo_ms=(ct[i]-r['sdk_attempt'])/MS)
        next_on=t[parts[ordinal][0]] if ordinal<len(parts) else end+2000*MS
        kd=m[:,3,4]
        k0,k1,k2=mt.searchsorted([start,end,next_on])
        require((m[k0:k1,3::4,4]==kd[k0:k1,None]).all(),'wheel KD')
        enters=np.flatnonzero((kd[k0:k1]==3)&(kd[k0-1:k1-1]==5))+k0
        z.update(entries=len(enters),mit_n=k1-k0,kd3=np.sum(kd[k0:k1]==3),
                 kd3_in_cmd_ms=(np.diff(mt[k0:k1+1])[kd[k0:k1]==3].sum()/MS))
        # Endpoint accounting above uses exact target publications. Also intersect with the command window.
        q=mt[k0-1:k1+1].copy();q[0]=start;q[-1]=end
        z['kd3_in_cmd_ms']=np.diff(q)[kd[k0-1:k1]==3].sum()/MS
        for lane,values,clock,h,lim in (
                ('gyro',abs(w).max(1),it,r['raw_imu_mono_ns'],10),
                ('feedback',abs(dq).max(1),jt,r['mono_ns'],4),
                ('wheels',abs(dq[:,3::4]).max(1),jt,r['mono_ns'],4)):
            a=response(clock,values,start,min(end,start+10000*MS),lim*MS)
            z.update({lane+'_'+k:v for k,v in a.items()})
            if a['status']=='observed':
                hit=a['first_ns']
                points[lane]=(hit,h[clock.searchsorted(hit)])
        if len(enters)==1:
            k=enters[0]
            at=mt[k]
            a,b=bounds(t[i-1],start,mt[k-1],at)
            leave=np.flatnonzero((kd[k+1:k2]==5)&(kd[k:k2-1]==3))+k+1
            z.update(enter=at,enter_ms=(at-start)/MS,enter_lo_ms=a,enter_hi_ms=b,
                     host_enter_ms=(mh[k]-ct[i])/MS,cmd_held_ms=(at-t[t.searchsorted(at,'right')-1])/MS,
                     leave_ms=(mt[leave[0]]-end)/MS if len(leave) else None,
                     **earlier_leg(mt,m,start,at))
            if i in pad:
                a,b=bounds(pad[i]['pad_previous_ns'],p,mt[k-1],at)
                z.update(pad_to_enter_ms=(at-p)/MS,pad_enter_lo_ms=a,pad_enter_hi_ms=b)
            points['MIT']=(at,mh[k])
            hit=axis_rows(key,r,k,rows)
            if hit:
                first,host,name=hit
                points['edge']=(first,host)
                z.update(first_joint=name,edge_ms=(first-at)/MS,edge_se2_ms=(first-start)/MS)
        rows['动作链'].append(z)
        frame(rows,key,video,points)

def run(dest):
    rows={k:[] for k in ['手柄','固定保持','动作链','轴窗','质量','可见时刻']}
    pins={str(k.relative_to(BASE)):v for k,v in PINS.items()}
    r,spans=lateral()
    cams=cameras('B')
    first=min(x['frames'][0,-1] for x in cams.values() if len(x['frames']))
    require(first>r['cmd_t'][-1],'B camera')
    analyse('B',r,{},rows)
    for key in ['D',*g.FILES]:
        r,video=reader(key,pins)
        analyse(key,r,video,rows)
    old={(r['turn'],r['joint']):r for r in read(OLD) if r['source']=='real'}
    require(len(old)==128,'legacy onset reference')
    for row in rows['轴窗']:
        f=old.pop((row['event'],row['axis']),None)
        if not f:continue
        require(int(row['mit_ns'])==int(f['at_ns']) and row['status']==f['status']
             and str(row['first_ns'] or '')==f['first_ns'],'clock replay '+str(row))
    require(not old,'legacy missing')
    d={int(r['start_ns']):r for r in read(PULSE) if r['clip']=='D'}
    for r in rows['动作链']:
        if r['event'].startswith('D'):
            z=d.pop(r['on'])
            require(int(z['stop_ns'])==r['off'],'pulse')
    require(not d,'population')
    for k,v in rows.items():table(dest/(k+'.csv'),v)
    write(dest/'事件来源.json',dict(inputs=pins,legacy={str(f.relative_to(ROOT)):sha(f) for f in (PULSE,OLD,Path(jr.__file__))},
         camera_check=SETS['B'][1],b_frame_first=first,b_spans=spans,
         tables={k:len(v) for k,v in rows.items()}))
if __name__=='__main__':run(Path(sys.argv[1]))

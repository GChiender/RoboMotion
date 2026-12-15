"""Sensor stream reassembly and local side-channel ablations."""
from heapq import merge
import numpy as np
from s2r_margin.timing_explore import inputs, CODES
from s2r_margin.timing_source import M, f, require
from .eye_gate import Recovery,Guarded,Watched
MODES=('memory','rejoin','guard','watch')
LABELS=CODES+[k+suffix for k in Guarded.limits for suffix in ('_missing','_active')]
MUTE={'mute_pad':{'pad'},'mute_pad_target':{'pad','target'},
      'mute_noise':{'pad','target','state'},'mute_all':{'pad','target','state'}}


def side_inputs(data):
    start,end=data[3:]
    side=[]
    raw=f.RAW/'主操作段_原频率.npz'
    require(f.digest(raw)==f.NPZ,'side inputs changed')
    with np.load(raw,allow_pickle=False) as z:
        wheels=np.array([3,7,11,15])
        require(tuple(z['joint_names'][wheels])==tuple(x+'_foot_joint' for x in ('FL','RL','FR','RR')),'wheels')
        for topic,label in [('gamepad','pad'),('target','target'),('state','state')]:
            h=z[topic+'_host_mono_ns']
            b=z[topic+'_board_ns']
            require(np.all(np.diff(h)>0) and np.all(np.diff(b)>0),'time')
            if label=='pad':
                require(z['gamepad_fields'][2]=='yaw','gamepad')
                y=z[topic][:,2]
            else:
                require(z[topic+'_fields'][1]=='velocity','velocity')
                y=np.abs(z[topic][:,wheels,1]).max(axis=1)
                if label=='state':
                    require(z['state_fields'][6]=='err_num','wheel feedback code')
                    y[np.any(z['state'][:,wheels,6]!=0,axis=1)]=np.nan
            side.extend((int(x),3,(label,float(v))) for x,v in zip(h,y,strict=True) if start-80*M<=x<=end)
    return sorted(side)


def make_stream(data,spec,side):
    kind,k,seq,base=spec
    if kind in MUTE:
        side=[(h,3,(key,0. if key in MUTE[kind] and base-200*M<=h<base+700*M else v))
              for h,m,(key,v) in side]
        spec=('mute_common_fresh',k,seq,base)
    raw=inputs(data,spec)
    if kind=='mute_noise':
        # Replay earlier, already received real gyro values into the fault generator.
        original=[v for h,t,v in data[0] if base-500*M<=h<base-80*M]
        require(len(original)>0,'missing gyro prefix')
        i=0
        for j,(h,src,args) in enumerate(raw):
            if src==0 and base<=h<base+700*M:
                raw[j]=(h,src,(args[0],original[i%len(original)]))
                i+=1
    return list(merge(raw,side,key=lambda q:q[:2]))


def run(times,stream,mode):
    require(mode in MODES,'strategy')
    g=Watched() if mode=='watch' else Guarded() if mode=='guard' else Recovery(link=mode=='rejoin')
    send=(g.sample,g.command,g.pair)
    if isinstance(g,Guarded):send+= (g.observe,)
    j=0
    out=[]
    for host in times:
        while j<len(stream) and stream[j][0]<=host:
            h,m,v=stream[j]
            if m<len(send):send[m](h,*v)
            j+=1
        reason,pulse=g.check(host)
        out.append((LABELS.index(reason),pulse))
    return np.asarray(out,np.uint8)

"""Offline maps and a motion cursor reconstructed solely from archived samples."""
import json,sys
from pathlib import Path
import numpy as np
from s2r_pairpath.atlas import read,digest,require
from .run import HERE,JOBS,SIX

def render(root):
    runs=read(root,'巡检/执行')
    startup=read(root,'巡检/开场')
    bank=json.loads((root/'新布局.json').read_text())['maps']
    items={}
    require([(r['site'],r['profile']) for r in runs]==JOBS and len(startup)==24,'matrix')
    for row in runs:
        s,p=row['site'],row['profile']
        room=bank[s]
        item=items.setdefault(s,dict(room={k:room[k] for k in ('size','start','boxes','points','label')},runs={},startup={}))
        b=root/'试验'/p/'4/ok'/s
        f=b/row['source'];m=b/'单穿/guard.npz'
        require(digest(f)==row['trace'] and digest(m)==row['monitor'],'bytes')
        with np.load(f) as z,np.load(m) as guard:
            state=z['plant'];v=z['observations'];cmd=z['command']
            pose=np.vstack([z['warm'][-1,:2],state[:,:2]])
            start=0 if p=='still' else 7400
            t=np.arange(start,start+3601,20)
            i=t//20
            data=guard['monitor']
            j=np.searchsorted(data[:,0],t,side='right')-1
            current=data[j,6].astype(int)
            current[j<0]=0
            samples=np.column_stack([np.rint(pose[i]*1000),np.rint(1000*cmd[i,2]),np.rint(1000*v[i,5]),
                np.rint(1000*np.linalg.norm(state[i,7:9],axis=1)),current,v[i,18]])
            track=pose[::20]
            info={k:row[k] for k in ('complete','reason','mode','fault_ms','first_rx','first_flag','latency_ms',
                'quiet_ms','zero_ms','travel_mm','yaw_deg','end_ms','raw_alerts','clear_ms','visits','stationary_ticks','qualified')}
            item['runs'][p]=dict(fields=info,begin=start,timeline=samples.astype(int).tolist(),path=np.rint(track*1000).astype(int).tolist())
    for row in startup:
        f=root/row['source']
        require(digest(f)==row['trace'] and row['site'] in SIX,'startup')
        items[row['site']]['startup'][row['arm']]={k:row[k] for k in ('fault_ms','first_command','distance_mm','spin_deg','issued_ticks','clear_again')}
    extra=read(root,'巡检/长重复')
    require(len(extra)==40,'extended')
    for row in extra:
        require(digest(root/row['source'])==row['trace'],'sustained content')
        items[row['site']].setdefault('extra',{})[row['arm']]={k:row[k] for k in ('fault_ms','first_rx','latency_ms','reason','from_rear_ms')}
    for row in read(root,'巡检/长重复正常'):
        items[row['site']]['streak']=[int(row[k]) for k in ('streak_front','streak_rear')]
    src=json.dumps(items,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    return Path(__file__).with_name('signal.html').read_text().replace('__DATA__',src)

if __name__=='__main__':
    action=sys.argv[1];f=HERE/'巡检地图.html';text=render(HERE)
    require(action in ('build','verify'),'mode')
    if action=='build':
        with f.open('x') as h:h.write(text)
    require(text==f.read_text(),'atlas')
    print('MATCH 140+24',digest(f))

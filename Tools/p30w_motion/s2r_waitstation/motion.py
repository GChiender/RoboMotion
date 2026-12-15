"""Zero motion requests and physical stability are different measurements."""
import numpy as np

def duration(z,a,b,index):
    if not (0<a<b and a%20==b%20==0 and b<=20*len(z['command'])):
        raise ValueError('grid')
    i,j=a//20,b//20
    ob=z['observations'][i:j]
    # The plant stores the state at the end of each 20 ms actuation interval.
    state=z['plant'][i-1:j]
    if (len(state)!=j-i+1 or not np.isfinite(state).all() or
        not np.array_equal(ob[:,0],np.arange(a,b,20)) or not (ob[:,1]==index).all() or
        not (ob[:,[6,17]]==1).all() or ob[:,[7,18]].any() or
        any(z[k][i:j].any() for k in ('command','requested'))):
        raise ValueError('motion, clock or stop evidence')
    return dict(ticks=len(ob),drift_mm=float(1000*np.linalg.norm(state[:,:2]-state[0,:2],axis=1).max()),
        peak_speed=float(np.hypot(state[:,7],state[:,8]).max()),peak_spin=float(abs(state[:,12]).max()),
        permit_ticks=int(ob[:,17].sum()),stop_ticks=int(ob[:,6].sum()),motion_ticks=0)

def inspect(z,doc,decisions):
    out=[]
    for d in decisions:
        a,b=d['captured'],d['decision']
        act=d['action']
        accepted,=(r for r in doc['events'] if r['status']=='ACCEPTED' and r['action_id']==act)
        reply,=(r for r in doc['replies'] if r['id']==act)
        done,=(r for r in doc['events'] if r['ms']==b)
        i,j=accepted['ms']//20,a//20
        pre=z['observations'][i:j]
        if not (i<j and reply['ms']==b and reply['accepted']==d['allow'] and
            done['requested']==d['step'] and done['proof']=='fresh' and done['done'] and
            done['em']<=.08 and abs(done['ed'])<=5. and b-accepted['ms']>=1500 and
            (not d['allow'] or (done['current_clear'] and done['stop'] and done['status']=='STEP_DONE'))):
            raise ValueError('binding or geometry')
        out.append(dict(accepted_ms=i*20,delay_photo_ms=a-i*20,delay_total_ms=b-i*20,
            unsettled=int((pre[:,6]==0).sum()),pre_peak=float(np.linalg.norm(z['plant'][i-1:j,7:9],axis=1).max()),
            receipt_mm=1000*done['em'],receipt_deg=done['ed'],geometry=done['proof'],
            **duration(z,a,b,d['step'])))
    return out

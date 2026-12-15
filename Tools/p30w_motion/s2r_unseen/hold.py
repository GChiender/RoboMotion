"""Use the start of the current, uninterrupted hold for the final eight-second deadline."""
import numpy as np
from s2r_earlystop.grade import sha,require,load,check_time

def terminal(mask,review,restarts):
    b=np.asarray(mask,dtype=bool)
    require(b.ndim==1 and len(b)>0 and b[-1],'no active hold')
    starts=(np.flatnonzero(b&~np.r_[False,b[:-1]])*20).tolist()
    ends=(np.flatnonzero(~b&np.r_[False,b[:-1]])*20).tolist()
    require([list(x[:2]) for x in restarts]==[list(row) for row in zip(starts[:-1],ends,strict=True)],'missing restart')
    require(review==starts[-1]+8000 and review<len(b)*20,'expired hold')
    return starts[-1]

# Frozen s2r_earlystop.grade.audit_graph, with the terminal deadline checked by interval.
def audit_graph(row,path,doc,item):
    mode=row['mode'];site=row['site']
    batch,s,k,*_=item['episode']
    file=next(p/(s+'-visible.json') for p in path.parents if (p/(s+'-visible.json')).is_file())
    require(sha(file)==row['messages_sha'],'message evidence')
    info=load(file);events=doc['events']
    phases={t:phase for t,_,phase,_,_ in info['audit']}
    hits=[];holds=[]
    for z in events:
        t=z['ms']
        if mode=='forecast':
            before=z['clear_input'];after=z['clear_delegated']
            require(z['early_phase']==phases[t] and after==(before and phases[t] in ('free','held')),'veto state')
            if phases[t] in ('watch','review'):
                require(z['status'] in ('HOLD','REVIEW') and 'STOP' in z['effects'] and not z['upstream']
                    and not z['permit'] and not z['done'] and not z['current_clear'],'graph still granting')
                hits.append(t)
        if z['status']=='HOLD' and t>=3000:holds.append(t)
    locked=[z for z in events if z['status']=='REVIEW']
    review=locked[0]['ms'] if locked else None
    require(not locked or (locked==[z for z in events if z['ms']>=review] and all(
       not z['permit'] and not z['upstream'] and {'STOP','ALERT'}<=set(z['effects']) for z in locked)),'review latch')
    with np.load(path) as z:
        o=z['observations'];q=z['plant'];cmd=z['command']
        blocked=np.flatnonzero(o[:,7]>.5)
        first=int(blocked[0])*20 if len(blocked) else None
        if review is not None:
            i=review//20
            require(not o[i:,17].any() and not z['requested'][i:].any(),'post rejection request')
            require(not cmd[i:].any(),'post rejection command')
            require(np.hypot(*q[-1,7:9])<=.01 and abs(q[-1,12])<=.05,'unstable after review')
    start=holds[0] if holds else None
    resume=row['resume_ms']
    if resume is not None:
        require(first==doc['restarts'][0][0] and start is not None and start<=first and resume-first<8000,'local clock')
        require(all(not e['upstream'] for e in events if start<=e['ms']<resume),'graph gap')
    if row['reason']=='hold_timeout':terminal(o[:,7]>.5,review,doc['restarts'])
    if row['reason']=='action_timeout':
        accepted=[z['ms'] for z in events if z['status']=='ACCEPTED']
        require(30000<=review-accepted[-1]<30200,'action budget')
    def span(t):
        if t is None:return None
        return (resume if resume is not None else review if review is not None else row['end_ms'])-t
    local=span(first);up=span(start);full=span(row['wide_ms'])
    empty=row['kind']=='avoid_clear'
    row.update(graph_hold_ms=start,local_hold_ms=first,relay_ms=hits[0] if hits else None,review_ms=review,
        graph_span_ms=up,local_span_ms=local,alert_span_ms=full,graph8=int(row['passed'] and (empty or check_time(up))),
        alert8=int(row['passed'] and (empty or check_time(full))))

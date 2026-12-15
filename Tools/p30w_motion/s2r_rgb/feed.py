"""Only veto a simulated motion request. Never infer range clearance from RGB."""
from .inputs import judge,require,MS,CAM,safe


class Buffer:
    """Consumer of service completions, with no lookahead and no overwriting of unseen hazards."""
    def __init__(self,rows,mode='dual'):
        require(mode in ('dual','person_only') and rows,'unknown or empty replay')
        self.rows=rows
        self.mode=mode
        self.base=rows[0]['ready_ns']
        self.prev=None
        self.time=-1
        self.n=0
        self.dead=False
        self.latest=None

    def consume(self,ms):
        require(type(ms) is int and ms>self.time,'tick order')
        self.time=ms
        now=self.base+ms*MS
        updates=[]
        seen=[]
        while self.n<len(self.rows) and self.rows[self.n]['ready_ns']<=now:
            row=self.rows[self.n]
            self.n+=1
            last=self.prev
            if last and (row['ready_ns']<=last['ready_ns'] or row['boot']!=last['boot']
                  or row['window']!=last['window'] or row['ready_ns']-last['ready_ns']>250*MS
                  or any(row['seq'].get(cam,-1)!=last['seq'].get(cam,-1)+1 for cam in CAM)):
                self.dead=True
            tag=judge(row)
            if set(row['seq'])!=set(CAM):self.dead=True
            if tag=='invalid':self.dead=True
            # person_only is solely an ablation on an independently cleared simulated route.
            if self.mode=='person_only' and tag=='obstacle':tag='no_alarm'
            seen.append(row['batch'])
            updates.append(tag)
            self.latest=tag
            self.prev=row
        if not self.prev or now-self.prev['ready_ns']>250*MS:self.dead=True
        if self.mode=='dual' and not self.dead and now-self.prev['ready_ns']+self.prev['age_ns']>250*MS:
            self.dead=True
        if not updates:updates=[self.latest]
        reason='invalid' if self.dead else next((a for a in updates if a!='no_alarm'),'no_alarm')
        return dict(reason=reason,invalid=self.dead,received=seen,batch=self.prev['batch'] if self.prev else None)


def dispatch(graph,ms,stopped,event,proof=None,connected=True):
    reason=event['reason']
    human=reason in ('near','uncertain')
    obstacle=reason in ('obstacle','other_alarm')
    valid=not event['invalid'] and reason in ('near','uncertain','obstacle','other_alarm','no_alarm')
    allowed=safe(reason,proof) and valid
    return graph.tick(ms,stopped,person=human,occupied=obstacle,healthy=valid,
                        visible=bool(valid and (human or obstacle or allowed)),
                        connected=connected,clearance_confirmed=allowed)

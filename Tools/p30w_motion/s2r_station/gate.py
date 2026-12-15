"""Bind the contact check to the current offline graph receipt, before signing."""
from hashlib import sha256
from s2r_initial.panel import Guard
from s2r_earlystop.inspection import Reader
from s2r_foresight.panel import Review,Contact

def connect(site,source=None):
    receipts=[]
    waiting=[]
    samples=[]
    def listen(ticket):
        fn=source(ticket)
        def poll(t):
            rows=fn(t)
            if type(rows) is tuple:
                for row in rows:
                    if type(row) is Contact:
                        samples.append(dict(same=row.ticket is ticket,sequence=row.sequence,
                            source=row.source,at=row.sample_ms,rx=row.receive_ms,
                            running=row.running,tripped=row.tripped))
            return rows
        return poll
    gate=Review(site,None if source is None else listen)

    class Observer(Reader):
        def vote(self,image):
            tag=super().vote(image)
            waiting.append((tag,image.copy()))
            return tag

    class Bound(Guard):
        def observe(self,ms,step,action,result):
            if self.reason:return False
            if len(waiting)!=1:return self.reject('frame_missing',ms,step,action)
            tag,image=waiting.pop()
            if tag!=result:return self.reject('frame_vote',ms,step,action)
            slot=len(receipts)+1
            rec=dict(slot=slot,step=step,action=action,captured=ms,decision=ms,pixels=sha256(image.tobytes()).hexdigest(),
                     vote=tag,samples=[],allow=False,reason='pending')
            receipts.append(rec)
            if not super().observe(ms,step,action,result):
                rec['reason']=self.reason
                return False
            samples.clear()
            if not gate.observe(ms,slot,action,image):
                self.current=None
                rec['reason']=self.reason='contact_'+gate.reason
                return False
            self.shot=image
            return True
        def consume(self,ms,step,action):
            if self.reason:return False
            if self.current is None or type(step) is not int or self.current[1:]!=(step,action):
                return self.reject('panel_missing_or_mismatched',ms,step,action)
            rec=receipts[-1]
            allow=gate.consume(ms,rec['slot'],action,self.shot,True)
            rec.update(samples=list(samples),decision=ms)
            if not allow:
                # The camera ledger keeps a pending normal observation. No consumed
                # entry is emitted, and the original Graph sees a latched fault.
                self.current=None
                rec['reason']=self.reason='contact_'+gate.reason
                return False
            approved=super().consume(ms,step,action)
            rec.update(allow=approved,reason='matched' if approved else self.reason)
            return approved
    return Bound,Observer,receipts

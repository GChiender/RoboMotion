"""Clocked simulator sensors. A sample may veto only after its arrival."""
from s2r_dispatch.proof import Range as Prior

class Range(Prior):
    def read(self,t,current,on=True):
        if type(t)!=int or t%20 or self.records and t!=self.records[-1][0]+20:
            raise ValueError('bad range clock')
        if on and t%40==0:
            self.queue.append((t+(20 if t%80 else 60),t,current is True))
        veto=False
        while self.queue and self.queue[0][0]<=t:
            _,stamp,clear=self.queue.popleft()
            veto|=not clear
            if self.stamp is None or stamp>self.stamp:
                self.stamp,self.recent=stamp,clear
        valid=self.recent is True and 0<=t-self.stamp<=100 and not veto
        self.records.append((t,self.stamp if self.stamp is not None else -999,int(current is True),
                             int(self.recent is True),int(veto),int(valid)))
        return valid

def tips(ready,service,first,flags):
    if (len(first)!=2 or len(flags)!=2 or service<=0 or not 0<=first[0]<=first[1]<=service or
            any(x not in (0,1,2) for x in flags)):raise ValueError('invalid emission')
    return [ready-(service*80+99)//100+(delta*80+99)//100 for delta,flag in zip(first,flags) if flag==1]

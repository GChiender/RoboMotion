"""One-way VETO for an offline auxiliary sensor. No scene clock or physical state."""
class Receiver:
    def __init__(self,site,*,duplicate=True):
        self.duplicate=duplicate
        self.site=site
        self.fault=self.stamp=self.clear=None
        self.last=-20
        self.busy=False

    def reject(self,why):
        if self.fault is None:self.fault=why
        return False

    def step(self,t,messages):
        if self.fault:return False
        if type(t) is not int or t!=self.last+20:return self.reject('clock')
        self.last=t
        for item in messages:
            if type(item) not in (tuple,list) or len(item)!=5:return self.reject('format')
            site,k,d,risk,quality=item
            if (site!=self.site or type(risk) is not bool or quality!='ok' or
                type(k) is not int or type(d) is not int or d-k!=80 or d>t or
                t-k>140 or (self.stamp is not None and k!=self.stamp+50)):
                return self.reject('packet')
            self.stamp=k
            if risk:
                self.busy=True
                self.clear=None
            elif not self.duplicate:self.busy=False
            elif self.busy:
                if self.clear is None:self.clear=k
                if k-self.clear>=1300:self.busy=False
        if self.stamp is None or t-self.stamp>140:return self.reject('lost')
        return not self.busy

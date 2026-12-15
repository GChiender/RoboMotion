import numpy as np
def rate(t,g,h,a,b,now):return None
def classify(v):return 'unknown'
def similarity(x,y):return False,0,0.
class Check:
    def step(self,t,host,pixels,raw,delta,age):
        repeated=getattr(self,'digest',None)==raw
        self.digest=raw
        return dict(cause='payload' if repeated else 'none',status='ok',motion=0,support=0,ncc=0.,lag=0)

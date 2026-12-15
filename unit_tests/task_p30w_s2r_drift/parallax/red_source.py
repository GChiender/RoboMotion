import numpy as np
def blend(a,b,q):return a+(b-a)*q
def decide(x,c):return int(any(v>t for v,t in zip(x,c) if v is not None))
def cells(x):return np.zeros(len(x),int)
def angular(x,p):return x*360./p
def residual(x,y):return dict(h50=np.median(np.linalg.norm(x-y,axis=1)))

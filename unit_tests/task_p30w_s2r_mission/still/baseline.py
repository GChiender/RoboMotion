"""Brightness-only comparator baseline."""
import numpy as np
MS=1_000_000
def extract(image):return image
def measure(a,b):
    k=int(np.count_nonzero(a!=b))
    return dict(flip=k,rate=k/a.size)
def signal(rate,threshold,t,h,age):return 'suspicious' if rate==0 else 'none'
def fit(rates):return 0

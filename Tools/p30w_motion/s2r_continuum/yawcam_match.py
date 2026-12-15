import numpy as np

def shift(a,b):
    return np.rint(np.clip(b.astype(float)+(a.mean()-b.mean()),0.,255.)).astype(np.uint8)

def mutual(forward,back):
    keep=[]
    for i,(j,ratio) in enumerate(forward):
        if not 0<=j<len(back):raise ValueError('index')
        k,r=back[j]
        if k==i and 0<=ratio<.75 and 0<=r<.75:
            keep.append((i,j,max(ratio,r)))
    return sorted(keep,key=lambda item:item[2])

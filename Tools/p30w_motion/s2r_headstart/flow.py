"""Dispatch complete JPEG sides and paired work in physical receive order."""
def schedule(dues,wait,prepare,submit):
    results=[]
    for i,t in enumerate(dues):
        if len(t)!=2 or i and min(t)<=max(dues[i-1]):raise ValueError('pair order')
        jobs=[None,None]
        for k in sorted((0,1),key=t.__getitem__):
            wait(t[k])
            jobs[k]=prepare(i,k)
        results.append(submit(i,jobs))
    return results

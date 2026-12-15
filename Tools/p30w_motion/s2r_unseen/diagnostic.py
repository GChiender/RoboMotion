"""Counterfactual rays at the same poses. Do not use to declare a scene clear."""
from collections import Counter
from pathlib import Path
import sys,hashlib
import numpy as np
from s2r_scenecam.edge_eval import diagnose
from s2r_lighting.rating import matched
from s2r_lighting.scene import Room
from .rooms import HERE,load,require,sha
from .run import MAIN,base
from .rating import csv_out
from .detour import SITE

def evidence(g):
    orig=MAIN/g
    other=HERE/'东廊'/g
    def path(root,pattern):
        p,=root.rglob(pattern)
        return p
    def record(root):return path(root,SITE+'_sr9_flat_clean/trace.npz')
    def pixels(root):return path(root,SITE+'-rgb.npz')
    p=record(orig);q=record(other)
    doc=load(p.with_name('review.json'))
    a=load(orig/'设计.json')['cases'][base.GROUPS[g]]['cfg']
    b=load(other/'设计.json')['cases'][base.GROUPS[g]]['cfg']
    m=a['maps'][SITE]
    block=b['closures'][SITE]['legs'][2]
    b['closures'][SITE]['legs'][2]=a['closures'][SITE]['legs'][2]
    require(a==b and a['closures'][SITE]['legs'][2]!=block,'not a single intervention')
    boxes=m['boxes'];room=Room(m)
    counter=[Room(dict(m,boxes=boxes[:i]+boxes[i+1:])) for i in range(len(boxes))]
    with np.load(p) as x,np.load(q) as y,np.load(pixels(orig)) as f,np.load(pixels(other)) as h:
        first=matched(x,y)
        require(first['difference']=='requested','not route')
        n=first['count'];t=n*20
        require(np.array_equal(x['plant'][:n],y['plant'][:n]) and np.array_equal(x['mit'][:n],y['mit'][:n]),'diverged before request')
        require(int(x['observations'][n,1])==int(y['observations'][n,1])==16,'branch')
        c=f['clock'];rgb=f['rgb']
        cut=int((c[:,0]<=t).sum())
        require(np.array_equal(rgb[:cut],h['rgb'][:cut]),'image drift')
        bad=np.flatnonzero(c[:,3]==2)
        require(len(bad) and not np.any(c[bad,1]) and min(c[bad,0])>200000,'unexpected incident')
        changed=Counter();cleared=Counter();expert=Counter();left=Counter()
        for j in bad:
            stamp=int(c[j,0])
            pose=x['plant'][stamp//20-1,:7]
            im=rgb[j];info=diagnose(im)
            require(info['vote']==2 and np.array_equal(im,room.frame(pose,0,None)),'render')
            expert[info['reason']]+=1
            left[info['six_l']>=10]+=1
            for i,trial in enumerate(counter):
                v=trial.frame(pose,0,None)
                if np.array_equal(v,im):continue
                changed[i]+=1
                if diagnose(v)['vote']==0:cleared[i]+=1
        ob=x['observations'];blocked=ob[:,7]>.5
        start=int(ob[np.flatnonzero(blocked&~np.r_[False,blocked[:-1]])[-1],0])
        review=next(r['ms'] for r in doc['events'] if r['status']=='REVIEW')
        require(review-start==8000 and doc['reason']=='hold_timeout' and not x['requested'][start//20:].any(),'terminal')
        out=[]
        for i,box in enumerate(boxes):
            out.append(dict(site=SITE,scenario=g,box=i+1,x1=box[0],y1=box[1],x2=box[2],y2=box[3],height=box[4],
               prefix_ms=t,prefix_images=cut,first_bad=int(c[bad[0],0]),last_bad=int(c[bad[-1],0]),start_ms=start,review_ms=review,
               x=float(ob[start//20,2]),y=float(ob[start//20,3]),invalid=len(bad),six=expert['six'],left=left[True],
               pixels_changed=changed[i],invalid_to_clear=cleared[i],trace=sha(p),new_trace=sha(q)))
        return out
if __name__=='__main__':
    data=[r for g in base.GROUPS for r in evidence(g)]
    csv_out(Path(sys.argv[1]),data)
    for r in data:
        if r['pixels_changed']:print(*(r[k] for k in ['scenario','box','prefix_ms','six','left','pixels_changed','invalid_to_clear']))

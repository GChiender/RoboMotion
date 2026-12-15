"""Find repeated views in long yaw candidates. No telemetry inputs."""
import csv,json,sys
from pathlib import Path
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from .optic import decode,shift,cross,intervals,table,batches,offline,f


def when(times,i,q):
    return int(times[i])+round(float(q)*(int(times[i+1])-int(times[i])))


def spans(dx,n,sign):
    return [j for j in range(len(dx)-1) if min(n[j:j+2])>=6
            and 4<=abs(dx[j+1]-dx[j])<=55 and cross(dx[j],dx[j+1],sign) is not None]


def key(im):
    kp,d=cv2.SIFT_create(nfeatures=850,contrastThreshold=.02).detectAndCompute(im[:290],None)
    return np.float32([k.pt for k in kp]),d


def align(a,b):
    if a[1] is None or b[1] is None or len(b[1])<2:return 0.,0,False
    good=[m for m,n in cv2.BFMatcher().knnMatch(a[1],b[1],k=2) if m.distance<.73*n.distance]
    if len(good)<12:return 0.,0,False
    x=np.float32([a[0][m.queryIdx] for m in good])
    y=np.float32([b[0][m.trainIdx] for m in good])
    mat,flags=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=5)
    if mat is None:return 0.,0,False
    mask=flags.ravel()==1
    n=int(mask.sum())
    ok=(n>=12 and n/len(x)>=.4 and np.ptp(x[mask,0])>200
        and .92<=mat[0,0]<=1.08 and abs(mat[0,1])<.08)
    dx=float(mat[0]@[320,152,1]-320)/2
    return dx,n,bool(ok)


def matches(job):
    frames,dx,board,event,i0,end,sign=job
    full={i:decode(frames[i],cv2.IMREAD_REDUCED_GRAYSCALE_2) for i in range(i0,end+1)}
    small={i:cv2.resize(x,(320,180),interpolation=cv2.INTER_AREA) for i,x in full.items()}
    keys={i:key(x) for i,x in full.items()}
    trace=np.cumsum(dx)
    results=[]
    for i in range(i0,end-15):
        first=i+15
        # Every possible nonlocal pair inside the visual run.
        offsets,counts=zip(*(shift(small[i],small[j]) for j in range(first,end+1)))
        for k in spans(offsets,counts,sign):
            j=first+k
            a,b=offsets[k:k+2]
            q=cross(a,b,sign)
            u,n0,g0=align(keys[i],keys[j])
            v,n1,g1=align(keys[i],keys[j+1])
            sq=cross(u,v,sign)
            good=g0 and g1 and sq is not None and abs(q-sq)<=.25
            frac=(sq+q)*.5 if good else q
            row=dict(camera=frames[i]['camera'],event=event,sign=sign,i=i,j=j,
                     patch0=a,patch1=b,n0=counts[k],n1=counts[k+1],sift0=u,sift1=v,
                     inliers0=n0,inliers1=n1,geom0=int(g0),geom1=int(g1),q_patch=q,q_sift=sq,
                     agree=int(good),start_ns=board[i],left_ns=board[j],right_ns=board[j+1],
                     return_ns=when(board,j,frac),pixels=sign*(trace[j]+frac*dx[j+1]-trace[i]))
            results.append(row)
    print(frames[0]['camera'],event,'accepted',sum(r['agree'] for r in results),'/',len(results),
          np.round([r['pixels'] for r in results if r['agree']],1),flush=True)
    return results


def main(out):
    pairs,hashes=batches()
    if hashes!=json.loads((out/'片源.json').read_text()):raise ValueError('source')
    jobs=[]
    for stream in zip(*pairs):
        rows=list(csv.DictReader((out/(stream[0]['camera']+'.csv')).open()))
        board=[int(v['board_ns']) for v in rows]
        if board!=[r['board_ns'] for r in stream]:raise ValueError('clock')
        dx=np.asarray([float(r['dx']) if int(r['n'])>=3 else 0. for r in rows])
        for event,(a,b,sign) in enumerate(intervals(dx),1):
            if any(int(r['n'])<3 or r['fault'] for r in rows[a:b+1]):raise ValueError('missing')
            jobs.append((stream,dx,board,event,a-1,b,sign))
    with ThreadPoolExecutor(4) as pool:
        results=sum(pool.map(matches,jobs),[])
    table(out/'回环候选.csv',results)


if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]))

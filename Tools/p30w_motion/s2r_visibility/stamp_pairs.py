"""Compare original device clocks and sequence IDs without changing frame pairing."""
import json, sys
from pathlib import Path
import numpy as np
from .stamp_data import CAM, SESSIONS, table, require, write, sha
from s2r_async.lease import TTL,MS,STEP

def valid(diff,guard):
    require(np.all(guard>=0),'guard')
    return abs(diff)+guard<=10*MS

def room(a,b,extra):
    require(len(a)==len(b)>1 and np.all(np.diff(a)>0) and np.all(np.diff(b)>0) and np.all(a<=b),'order')
    return a[:-1]+TTL-STEP-b[1:]-extra

def phase_failures(deadline,ready,extra):
    now=ready+extra
    return np.array([np.sum(now+(ready[0]+i*MS-now)%STEP>deadline) for i in range(20)])

def nearest(ts,ref):
    require(len(ref)>0 and np.all(np.diff(ref)>0),'reference')
    j=np.searchsorted(ref,ts)
    a=np.maximum(j-1,0);b=np.minimum(j,len(ref)-1)
    return np.where(abs(ts-ref[a])<=abs(ts-ref[b]),a,b)

def stream(root,sources,cam):
    meta={}
    for f in sorted((root/'同步影像'/cam).glob('[0-9]*.jsonl')):
        require(f.resolve()==f,'link')
        sources[str(f.relative_to(root))]=sha(f)
        pos=0
        with f.open() as fp:
            for line in fp:
                r=json.loads(line)
                require(r['v4l2_flags']==73729 and r['board_unix_ns']==r['v4l2_mono_ns']+r['clock_offset_ns']
                     and r['offset_bytes']==pos and r['jpeg_markers'] and r['board_dequeue_mono_ns']>=r['v4l2_mono_ns'],'input')
                pos+=r['length_bytes']
                key=(r['epoch'],r['boot_id'])
                meta.setdefault(key,[]).append((r['sequence'],r['v4l2_mono_ns'],r['board_dequeue_mono_ns'],
                    r['board_unix_ns'],r['clock_uncertainty_ns'],r['host_rx_mono_ns']))
        require(f.with_suffix('.mjpg').stat().st_size==pos,'length')
    return {k:np.array(rows,dtype=np.int64).T for k,rows in meta.items()}

def runs(mask):
    ix=np.flatnonzero(mask)
    if not len(ix):return 0,-1,-1
    chunk=max(np.split(ix,np.flatnonzero(np.diff(ix)>1)+1),key=len)
    return len(chunk),int(chunk[0]),int(chunk[-1])

def compare(name,ep,x,y,summary,phases,window,ar):
    require(np.all(np.diff(x,axis=1)[[0,1,2,3,5]]>0) and np.all(np.diff(y,axis=1)[[0,1,2,3,5]]>0),'clock reversal')
    seq,i,j=np.intersect1d(x[0],y[0],assume_unique=True,return_indices=True)
    a=x[:,i]; b=y[:,j]
    diff=a[3]-b[3];guard=a[4]+b[4]
    keep=valid(diff,guard)&(np.maximum(a[4],b[4])<=MS)
    low=np.minimum(a[1],b[1]); high=np.maximum(a[2],b[2])
    prev=keep[1:]&keep[:-1]&(np.diff(seq)==1)
    previous=np.where(prev)[0]
    spare=room(low,high,0)
    require(len(previous)>0,'no adjacent valid pairs')
    other=nearest(x[3],y[3])
    ideal=valid(x[3]-y[3,other],x[4]+y[4,other])
    ids=np.arange(min(x[0,0],y[0,0]),max(x[0,-1],y[0,-1])+1)
    full=np.zeros(len(ids),bool)
    full[seq-ids[0]]=keep
    longest,left,right=runs(full)
    m=np.argmax(abs(diff))
    good_dq=(np.maximum(a[2]-a[1],b[2]-b[1]))[keep]
    summary.append(dict(session=name,epoch=ep,video0=len(x[0]),video2=len(y[0]),present=len(seq),union=len(ids),
        rear_only=len(x[0])-len(seq),front_only=len(y[0])-len(seq),missing_both=len(ids)-len(x[0])-len(y[0])+len(seq),
        valid=int(sum(keep)),rejected=int(sum(~keep)),earlier_rear=int(sum(diff<0)),negative_host=int(sum(a[5]<b[5])),
        diff_min_ms=diff.min()/MS,diff_median_ms=np.median(diff)/MS,diff_max_ms=diff.max()/MS,
        worst_seq=seq[m],changed_nearest=int(sum(y[0,other]!=x[0])),recoverable_other=int(sum(ideal&(y[0,other]!=x[0]))),
        longest=longest,first=ids[left],last=ids[right],same_pair_min_ms=good_dq.min()/MS,
        bwd_slack_min_ms=spare[prev].min()/MS,bwd_slack_p01_ms=np.percentile(spare[prev],1)/MS,
        bwd_slack_p50_ms=np.median(spare[prev])/MS,bwd_slack_p99_ms=np.percentile(spare[prev],99)/MS))
    for ms in (0,10,20,30):
        failure=phase_failures((low[:-1]+TTL)[prev],high[1:][prev],ms*MS)
        links=(spare>=ms*MS)&prev
        contiguous=np.zeros(len(ids),bool)
        contiguous[seq[1:]-ids[0]]=links
        n,l,r=runs(contiguous)
        for phase,miss in enumerate(failure):
            phases.append(dict(session=name,epoch=ep,cost_ms=ms,phase_ms=phase,valid_pairs=int(sum(keep)),
                links=int(sum(prev)),lost_pairs=len(ids)-int(sum(keep)),lost_links=len(ids)-1-int(sum(prev)),
                full_margin=int(sum(links)),phase_miss=miss,max_contiguous_links=n))
    for l in range(0,len(ids),600):
        hi=min(l+600,len(ids)); block=(seq>=ids[l])&(seq<=ids[hi-1])
        if block.any():
            window.append(dict(session=name,epoch=ep,start=ids[l],end=ids[hi-1],present=sum(block),
                accepted=sum(keep&block),delta_min_ms=diff[block].min()/MS,
                delta_median_ms=np.median(diff[block])/MS,delta_max_ms=diff[block].max()/MS))
    ar[name+str(ep)+'rear']=x
    ar[name+str(ep)+'front']=y

def run(dest):
    sources={};summary=[];phases=[];window=[];ar={}
    for name,root in SESSIONS.items():
        sources[name]={}
        xa,xb=[stream(root,sources[name],cam) for cam in CAM]
        require(xa.keys()==xb.keys(),'boot')
        for key in sorted(xa):
            compare(name,key[0],xa[key],xb[key],summary,phases,window,ar)
    table(dest/'全程.csv',summary)
    table(dest/'拍间余量.csv',phases)
    table(dest/'逐段相位.csv',window)
    np.savez_compressed(dest/'双路时标.npz',**ar)
    write(dest/'目录摘要.json',sources)
    for r in summary:print(r)
if __name__=='__main__':run(Path(sys.argv[1]))

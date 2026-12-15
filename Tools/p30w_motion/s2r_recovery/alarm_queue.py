"""Evidence-only review queue. Preserve both per-view detections and control-clock identity."""
from pathlib import Path
from collections import Counter
import sys,json,csv
from .alarm_review import ROOT,FILES,digest,read,require,save
from .alarm_content import flags,intervals,review

def run(dest):
    frame=ROOT/'clock/frames.jsonl'
    link=ROOT/'links/associations.csv'
    gpu=ROOT/'replay/gpu.jsonl'
    require(digest(frame)=='591b1433a8777aa35f390d426023607637fc6424ce29d0624adb7ccfec70e5cf' and
            digest(link)=='f8e87b5d7c3f051987156be101d05ae8fb7edb4d92f71c2f98b7c63837b0e3f9' and digest(gpu)==FILES[gpu],'inputs')
    with link.open(encoding='utf-8-sig') as f:joins=list(csv.DictReader(f))
    frames=iter(read(frame)); rows=[];state=[];counts=Counter();first_only=[]
    for i,(g,j) in enumerate(zip(read(gpu),joins,strict=True)):
        seq=g['seq']
        require(seq==i+11099==int(j['sequence']),'seq')
        views=g['views']
        r0,f0=[flags(v['first']) for v in views]
        r1,f1=[flags(v['full']) for v in views]
        rear,front,tag=review(r0,f0,r1,f1)
        risk=bool((rear|front)&6)
        state.append((r0,f0,r1,f1,tag))
        counts[tag]+=1
        for side,(v,bits) in enumerate(zip(views,(rear,front),strict=True)):
            m=next(frames)
            camera=v['camera']
            require(m['source_seq']==seq and m['sha256']==v['sha256'] and m['camera']==camera,'source identity')
            before=flags(v['first'])
            after=flags(v['full'])
            require(before|after==bits and bits&1,'alarm lost')
            item=dict(seq=seq,camera=camera,tag=tag,risk=int(risk),first=before,full=after,review_bits=bits,
                 board_ns=m['board_ns'],host_ns=m['host_ns'],first_ns=g['first'][side],full_ns=g['done'],
                 strict_imu=int(j[camera+'_strict_imu']=='matched'),three=int(m['strict']),sha256=m['sha256'])
            for name in ('imu','state','target'):
                for field in ('chunk','line','status','age_ns'):item[name+'_'+field]=m['refs'][name][field]
            if tag=='first_only' and before&6:first_only.append(item)
            rows.append(item)
    require(next(frames,None) is None and len(rows)==12800,'missing stream')
    cuts=intervals(state)
    result=[]
    for a,b,(r0,f0,r1,f1,tag) in cuts:
        result.append(dict(first_seq=a+11099,last_seq=b+11099,count=b-a+1,tag=tag,
              rear_initial=r0,front_initial=f0,rear_full=r1,front_full=f1))
    restored=[(v['rear_initial'],v['front_initial'],v['rear_full'],v['front_full'],v['tag']) for v in result for _ in range(v['count'])]
    require(restored==state and all(r['review_bits']&1 for r in rows),'lossy')
    save(dest/'复核时标.csv',rows)
    save(dest/'两阶段连续段.csv',result)
    save(dest/'初判保留.csv',first_only)
    summary=dict(pairs=len(state),runs=len(result),counts=dict(counts),
                 origin={str(p):digest(p)for p in (frame,link,gpu)},
                 flagged_pairs=sum(r['risk'] for r in rows[::2]),review_only=True)
    with (dest/'复核统计.json').open('x') as f:json.dump(summary,f,indent=2)
    print(summary)
if __name__=='__main__':run(Path(sys.argv[1]))

"""Fixed archived V10 on a controlled visibility challenge. No image export."""
import sys
import os
from pathlib import Path
import numpy as np
import cv2
from s2r_rgb import fresh
from s2r_rgb.inputs import V10,jsonl,sha,require,GT,PRED,write,lines
from s2r_rgb.labels import RESTART
from s2r_sweep.eyes import match,iou

VISION=fresh.LAB/'P30W_仿真训练'/fresh.TAG/'视觉'
OLD=VISION/'交付复核01/old.jsonl'
OLD_SHA='1c6057e2831d9cdd94d7c1941e8823a29fe82da4b0b69b62c65df5e8677e9aeb'
MODES=('clean','cover25','cover50','blur9','blur33','dark','black','old20')


def alter(x,mode,old):
    if mode=='old20':return old.copy()
    if mode=='clean':return x.copy()
    if mode=='dark':return np.rint(x*.1).astype('u1')
    if mode=='black':return np.zeros_like(x)
    if mode in ('blur9','blur33'):return cv2.blur(x,(int(mode[4:]),1))
    if mode in ('cover25','cover50'):
        v=x.copy()
        w=v.shape[1]
        n=w//(4 if mode=='cover25' else 2)
        lo=(w-n)//2
        v[:,lo:lo+n]=90
        return v
    raise ValueError('mode')


def corpus():
    files=[V10.parent/'eval/labels.jsonl',V10.parent/'v6/restart_review/labels.jsonl',
           V10/'predictions.jsonl.gz',OLD]
    require([sha(p) for p in files]==[GT,RESTART,PRED,OLD_SHA],'historical labels')
    labels,restart,old,batches=map(jsonl,files)
    ann={q['sha256']:dict(q,group=g) for g,s in [('main',labels),('restart',restart)] for q in s}
    by_hash={q['sha256']:q for q in old}
    require(len(ann)==126 and len(by_hash)==4222,'corpus')
    chosen=[b for b in batches if any(v['sha256'] in ann for v in b['views'])]
    require(len(chosen)==65 and sum(v['sha256'] in ann for b in chosen for v in b['views'])==126,'selected')
    return chosen,ann,by_hash


def metrics(pred,label):
    state=fresh.anonymous(pred)
    boxes=[q['bbox_xyxy'] for q in pred['people']]
    hits=match(label.get('people',[]),boxes)
    left=set(range(len(boxes)))-set(hits.values())
    ignore=sum(any(iou(boxes[j],v)>=.5 for v in label.get('ignore',[])) for j in left)
    linked=pred['occupancy'][hits[0]]['status'] if 0 in hits else 'none'
    return dict(alarm=int(state['alarm']),person_risk=int(bool(state['near'] or state['uncertain'])),
                scene=int(pred['scene']['kind']=='obstacle'),people=len(boxes),matches=len(hits),linked=linked,
                extra=len(left)-ignore,ignored=ignore)


def run(out):
    def offline(event,args):
        if event in ('socket.connect','socket.sendto','socket.getaddrinfo'):raise RuntimeError('offline')
    sys.addaudithook(offline)
    require(len(os.sched_getaffinity(0))<=4,'cores')
    fresh.verified()
    batches,ann,stored=corpus()
    sys.path.insert(0,str(V10))
    from policy10 import Patrol10
    from overlap9 import build,overlap,torch
    from source import read
    torch.set_num_threads(1);cv2.setNumThreads(1)
    warm=[[read(v['camera'],v['segment'],v['idx']) for v in b['views']] for b in jsonl(OLD)[:2]]
    net=overlap(build(),warm)
    print('frozen V10',torch.cuda.get_device_name(),len(batches),flush=True)
    records=[]
    for n,b in enumerate(batches):
        if n%4==0:
            import gc
            gc.collect();torch.cuda.empty_cache()
        pairs=[]
        prior=[]
        for q in b['views']:
            current=read(q['camera'],q['segment'],q['idx'])
            earlier=read(q['camera'],q['segment'],q['idx']-20)
            a=current[1];z=earlier[1]
            require(a['sha256']==q['sha256'] and a['sequence']==q['sequence'] and q['idx']>=20
                    and a['boot_id']==z['boot_id'] and z['pts']<a['pts'] and z['sequence']<a['sequence'],'older')
            pairs.append(current);prior.append(earlier)
        for mode in MODES:
            net.fresh()
            policy=Patrol10()
            group=[(alter(x,mode,prev[0]),dict(meta)) for (x,meta),prev in zip(pairs,prior,strict=True)]
            features=net.eval(group)
            pred=[policy.process(x,*features[j])[1] for j,(x,_) in enumerate(group)]
            torch.cuda.synchronize()
            for j,(_,meta) in enumerate(group):
                k=meta['sha256'];lab=ann.get(k,{})
                z=prior[j][1]
                records.append(dict(batch=b['batch'],size=len(group),mode=mode,camera=meta['camera'],
                      sha256=k,seq=meta['sequence'],old_hash=z['sha256'],old_seq=z['sequence'],
                      age_ms=round(1000*(meta['pts']-z['pts']),3),result=metrics(pred[j],lab)))
        if n%10==0:print(n,flush=True)
    out.mkdir(exist_ok=False)
    lines(out/'逐帧.jsonl',records)
    write(out/'复测.json',dict(script=sha(Path(__file__)),model=fresh.LOCK,gt=GT,restart=RESTART,old=OLD_SHA,
        pred=PRED,modes=MODES,torch=torch.__version__,opencv=cv2.__version__,gpu=torch.cuda.get_device_name(),
        digest=sha(out/'逐帧.jsonl'),records=len(records)))


if __name__=='__main__':run(Path(sys.argv[1]))

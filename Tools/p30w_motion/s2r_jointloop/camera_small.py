"""Secondary-detector resolution test. Same weights, labels only read during offline scoring."""
import json,sys,time
from pathlib import Path
from collections import Counter
from s2r_rgb.inputs import require,sha,jsonl,lines,write,GT,PRED
from s2r_contact.rgb_history import OLD
from s2r_recheck.rgb_delivery import identity
from .camera_run import batches,setup,offline,replay,now,f

H,W=432,768
SHOES='240a54eed6f7367cf1419322ad89af1ff0d02292914fa7e5fbd8675bb6c06e27'


def inverse(box,h,w):
    require(h*1280==w*720 and h>0,'full frame aspect')
    return [round(c*1280/w,2) for c in box]


def change(a,b):
    risk=lambda v:bool(v['near'] or v['uncertain'])
    return dict(lost_alarm=bool(a['alarm'] and not b['alarm']),added_alarm=bool(b['alarm'] and not a['alarm']),
            lost_people_risk=risk(a) and not risk(b),added_people_risk=risk(b) and not risk(a),
            near_decreased=b['near']<a['near'],people_decreased=b['people']<a['people'])


def compact(net):
    from overlap9 import Dense,torch
    class Lower(Dense):
        def finish(self):
            # The archived Dense.finish assumes input resolution. Undo scaling *before* rounding.
            with torch.autocast('cuda'):
                boxes=self.model.rpn.box_coder.decode(self.deltas,self.anchors).view(2,-1,4)
                boxes,_=self.model.rpn.filter_proposals(boxes,self.objectness,self.sizes,self.levels)
                out,_=self.model.roi_heads(self.features,boxes,self.sizes)
            result=[]
            for r,(h,w) in zip(out,self.sizes,strict=True):
                z=torch.cat((r['boxes'],r['labels'][:,None],r['scores'][:,None]),1).cpu().tolist()
                result.append([dict(kind={1:'person',62:'chair'}[i],bbox_xyxy=inverse(b,h,w),
                          score=round(s,5),source='rcnn') for *b,i,s in z if i in (1,62)])
            return result
    t=net.second.net.transform
    restore=(t.min_size,t.max_size)
    try:
        t.min_size=(H,);t.max_size=W
        with torch.inference_mode():alt=Lower(net.second)
        require(all((h,w)==(H,W) for h,w in alt.sizes),'resize')
        return alt
    finally:
        # Keep the single-side fallback unchanged (only two singles on the old data).
        t.min_size,t.max_size=restore


def key(r):return r['camera'],r['segment'],r['idx']


def score(label,shoe,d):
    from fair import grade
    result=grade(label['people'],d['people'],label.get('ignore',[]),shoe['shoes'])
    pairs={i:j for i,j,_ in result['linked']}
    occupancy=d['occupancy'][pairs[0]]['status'] if 0 in pairs and label['occupied'] else None
    return dict(gt=len(label['people']),pred=len(d['people']),hit=len(result['hit']),
           fp=len(result['fp']),miss=len(result['miss']),shoe=len(result['shoe']),ignore=len(result['ignore']),
           occupied=int(label['occupied'] is True),near_hit=int(occupancy=='near_in_lane'),
           linked_warning=int(occupancy in ('near_in_lane','uncertain')),
           obstacle=int(label['obstacle'] is True),obstacle_hit=int(label['obstacle'] is True and d['scene']['kind']=='obstacle'),
           clear=int(label['clear'] is True),false_alarm=int(label['clear'] is True and d['alarm']))


def validate_history(vision):
    sources=[vision/'交付复核01/old.jsonl',f.V/'predictions.jsonl.gz',
              f.V.parent/'eval/labels.jsonl',f.V.parent/'v8/parts/shoe_labels.jsonl']
    require([sha(p) for p in sources]==[OLD,PRED,GT,SHOES],'historical input')
    clips,truth,labs,shoes=map(jsonl,sources)
    labels={key(x):x for x in labs};feet={key(x):x for x in shoes}
    result=Counter()
    for v in truth:
        k=key(v)
        if k in labels:
            require(v['sha256']==labels[k]['sha256']==feet[k]['sha256'],'label')
            result.update(score(labels[k],feet[k],v['V10']))
    require(len(labels)==len(feet)==96 and result['hit']==73 and result['gt']==82 and result['fp']==5,
            'original evaluation')
    return clips,truth,labels,feet


def history(net,out,inputs):
    from source import read
    from policy10 import Patrol10
    import torch
    clips,truth,labels,feet=inputs
    refs=iter(truth)
    policy=Patrol10()
    net.fresh()
    before=now()
    rows=[]
    with (out/'old_small.jsonl').open('x') as fp:
        for i,b in enumerate(clips):
            t=now()
            pair=[read(v['camera'],v['segment'],v['idx']) for v in b['views']]
            start=now()
            feat=net.eval(pair)
            preds=[policy.process(im,*x) for (im,_),x in zip(pair,feat,strict=True)]
            torch.cuda.synchronize()
            done=now()
            for (_,seen),ref,(_,candidate) in zip(pair,b['views'],preds,strict=True):
                orig=next(refs)
                require(identity(seen,ref) and all(orig[k]==v for k,v in seen.items()),'history identity')
                k=key(orig)
                base=f.anonymous(orig['V10']);sm=f.anonymous(candidate)
                r=dict(batch=i,camera=k[0],segment=k[1],idx=k[2],sha256=orig['sha256'],sidecount=len(pair),
                       seq=orig['sequence'],before=t,infer=start,done=done,original=base,candidate=sm,**change(base,sm))
                if k in labels:
                    r['gold']=score(labels[k],feet[k],orig['V10'])
                    r['test']=score(labels[k],feet[k],candidate)
                rows.append(r)
                fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
            if i%300==0:print('history',i,'seconds',(done-before)*1e-9,flush=True)
    require(next(refs,None) is None and len(rows)==4222 and sum('test' in r for r in rows)==96,'unscored')
    print('history complete',len(rows),'lost alerts',sum(r['lost_alarm'] for r in rows),flush=True)


def run(out):
    offline()
    require(not (out/'alternate.json').exists(),'existing run')
    pairs,_=batches()
    original=jsonl(out/'gpu.jsonl')
    require(len(original)==5301,'full run must complete first')
    sys.path.insert(0,str(f.V))
    import common10
    inputs=validate_history(out.parent)
    net,warm,meta=setup(out.parent)
    before=net.dense
    alt=compact(net)
    write(out/'alternate.json',dict(**meta,alternate=alt.sizes,code=sha(Path(__file__)),history=OLD,labels=GT,
          shoes=SHOES,predictions=PRED,first=[0,599],tail=[5000,5300],full_sha=sha(out/'gpu.jsonl')))
    for name,model,clip in [('native_tail',before,pairs[5000:]),('small_tail',alt,pairs[5000:]),
                            ('small_start',alt,pairs[:600])]:
        print('run',name,flush=True)
        net.dense=model
        replay(net,warm,clip,out/(name+'.jsonl'))
    history(net,out,inputs)


if __name__=='__main__':run(Path(sys.argv[1]))

"""Frozen four-image RGB mirror branch evaluated before the remaining V10 stages."""
from pathlib import Path
import sys,time,json,gzip,os
import numpy as np
from . import fresh as f
from .fresh import require,digest

FIELDS=('camera','segment','idx','sha256','sequence')
OLD='770a5280a47728896a92acd5faa66914a4d067e015c7a9a8ad3892246bdf2b38'
RECENT='69cad9401d16a60cd39b2cd1481c7cf0725e80053ed068aab2d6dd6f7dfb0eca'


def report(m,ref,raw):
    require(all(m[k]==ref[k] for k in FIELDS),'mixed observations')
    return dict(raw,v10_alarm=ref['alarm'],combined_alarm=raw['alarm'] or ref['alarm'])


def group(rows):
    i=0
    while i<len(rows):
        one,two=rows[i],rows[i+1] if i+1<len(rows) else None
        n=2 if (two and one['camera']=='video0' and two['camera']=='video2' and
                one.get('boot_id')==two.get('boot_id') and abs(one['pts']-two['pts'])<=.05) else 1
        yield rows[i:i+n]
        i+=n


def run(ref,dest):
    def offline(event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):raise RuntimeError('offline only')
    sys.addaudithook(offline)
    for name in ['HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE']:os.environ[name]='1'
    pairs,_=f.verified()
    old=f.V/'predictions.jsonl.gz'
    require(digest(old)==OLD and digest(ref)==RECENT,'V10 reference')
    latest=[json.loads(s) for s in ref.read_text().splitlines()]
    with gzip.open(old) as stream:
        history=[dict({k:v for k,v in r.items() if k not in ('V9','V10','ego')},alarm=r['V10']['alarm'])
                 for r in (json.loads(l) for l in stream)]
    require(len(history)==4222 and len(latest)==1152,'sample count')
    sys.path.insert(0,str(f.V))
    import common10
    from source import read
    from overlap9 import optimize,build,torch,cv2,SIZE,reflect,merged,decode_cpu,CLASSES
    net=optimize(build())
    @torch.inference_mode()
    def infer(images):
        small=[cv2.resize(im,SIZE,interpolation=cv2.INTER_AREA) for im,_ in images]
        if len(small)==1:small+=small
        lg,bb,maps,attr,_,_=net.batch(small+reflect(small),net.main)
        scores=torch.stack([lg[:,:,s].amax(-1) for s in net.enc.ids],-1).float().sigmoid()
        pos=bb[:,:,:2];rad=bb[:,:,2:]/2
        corners=torch.cat((pos-rad,pos+rad),-1).float().clamp(0,1)
        tensor=torch.cat((corners,scores),-1).cpu()
        mapped=maps.float().cpu().numpy()
        attrib=attr.float().cpu().numpy()
        props=decode_cpu(tensor,CLASSES,.18,8)
        joined=list(merged([(props[j],mapped[j],attrib[j%2],[]) for j in range(4)]))
        return [net.lane.one((im,m['camera'],m['pts'],m['boot_id']),joined[j]) for j,(im,m) in enumerate(images)]
    for pair in pairs[:2]:infer(f.decode(pair))
    dest.mkdir(parents=True)
    for name,records in [('fresh',latest),('old',history)]:
        net.fresh()
        result=[]
        for k,pack in enumerate(group(records)):
            before=time.perf_counter()
            if name=='old':
                images=[read(m['camera'],m['segment'],m['idx']) for m in pack]
            else:
                images=f.decode(pairs[k])
            torch.cuda.synchronize()
            start=time.perf_counter()
            predictions=infer(images)
            torch.cuda.synchronize()
            end=time.perf_counter()
            for (_,m),q,truth in zip(images,predictions,pack,strict=True):
                out=report(m,truth,f.anonymous(q['tuned']))
                result.append(dict(**{a:m[a]for a in FIELDS},**out,batch=k,size=len(pack),pts=m['pts'],
                                  pair_ms=(end-start)*1000,decode_ms=(start-before)*1000,fallback=bool(q['fallback'])))
            if k%300==0:print(name,k,round(result[-1]['pair_ms'],3),flush=True)
        require(len(result)==len(records),'count')
        target=dest/(name+'.jsonl')
        with target.open('x') as fp:
            for r in result:fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
        print('finished',name,len(result),digest(target),flush=True)
    with (dest/'run.json').open('x') as fp:
        json.dump(dict(script=digest(Path(__file__)),fresh_reference=RECENT,old_reference=OLD,
          v10=f.LOCK,opencv=cv2.__version__,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
          outputs={k:digest(dest/(k+'.jsonl')) for k in ['fresh','old']}),fp,indent=2)


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))

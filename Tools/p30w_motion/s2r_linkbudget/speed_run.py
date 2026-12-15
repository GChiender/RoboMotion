"""Measure exactly one in-memory paired detector scheduling change."""
import sys,json,time
from pathlib import Path
from unittest.mock import patch
from .speed import regions
from s2r_reserve import fast_pair as ref

FROZEN='9306b0bb4a781e05249cc7d2c9560709c1db61f837a886f03fc10b8a70bbf182'
ARMS=['splitA1','splitB1','splitB2','splitA2']

def candidate(net,pair,pool,stream,trace):
    import overlap9 as v
    torch=v.torch
    images=[im for im,_ in pair]

    @torch.inference_mode()
    def secondary():
        with torch.cuda.stream(stream):
            net.dense.launch(images)
            native=net.dense.finish()
            trace['native']=time.monotonic_ns()
            crops=[];owner=[];decoded=[]
            for i,ns in enumerate(native):
                for b in v.seats(ns):
                    x,y,u,z=v.rect(b)
                    crops.append((v.cv2.resize(images[i][y:z,x:u],net.aux.size,interpolation=v.cv2.INTER_LINEAR),b))
                    owner.append(i)
            for a in range(0,len(crops),2):
                slots=crops[a:a+2];lg2,bb2=net.batch([t for t,b in slots],net.aux)
                decoded.extend(v.decode(lg2,bb2,net.query.ids,v.QUEST,.10,4,slots))
            return native,regions(owner,crops,decoded)
    aux=pool.submit(secondary)
    sm=[v.cv2.resize(im,v.SIZE,interpolation=v.cv2.INTER_AREA) for im in images]
    lg,bb,maps,attr,heat,dist=net.batch(sm+v.reflect(sm),net.main)
    scores=torch.stack([lg[:,:,s].amax(-1) for s in net.enc.ids],-1).float().sigmoid()
    pos=bb[:,:,:2];rad=bb[:,:,2:]/2
    corners=torch.cat((pos-rad,pos+rad),-1).float().clamp(0,1)
    tensor,maps,attr=[t.to('cpu',non_blocking=True) for t in (torch.cat((corners,scores),-1),maps,attr)]
    torch.cuda.current_stream().synchronize()
    old=v.decode_cpu(tensor,v.CLASSES,.18,8)
    maps=maps.float().numpy();attr=attr.float().numpy()
    props=list(v.merged([(old[j],maps[j],attr[j%2],[]) for j in range(4)]))
    bases=[net.lane.one((im,r['camera'],r['pts'],r['boot_id']),props[j]) for j,(im,r) in enumerate(pair)]
    person=v.decode_head(heat,dist)
    native,regions_by_lens=aux.result()
    return [(dict(**m,fallback=bases[j]['fallback']),bases[j]['tuned'],
             dict(rcnn=native[j],b=person[j],flip=v.restore(person[j+2])),regions_by_lens[j]) for j,(_,m) in enumerate(pair)]

def run(dest):
    ref.require(ref.digest(Path(ref.__file__))==FROZEN,'change in reference')
    dest.mkdir()
    original=ref.split
    sequence=iter((arm,j) for arm in ARMS for j in range(4465,5049))
    def measure(net,pair,pool,stream,trace):
        arm,j=next(sequence)
        ref.require(all(m['sequence']==j for _,m in pair),'unexpected sample')
        return (candidate if arm.startswith('splitB') else original)(net,pair,pool,stream,trace)
    with patch.object(ref,'split',measure):
        ref.run(dest,ARMS)
    ref.require(next(sequence,None) is None,'short measurement')
    meta=json.loads((dest/'启动.json').read_text())
    meta['implementation']={p.name:ref.digest(p) for p in [Path(__file__),Path(__file__).with_name('speed.py')]}
    meta['reference']=FROZEN
    with (dest/'运行.json').open('x') as out:json.dump(meta,out,ensure_ascii=False,indent=2)
if __name__=='__main__':run(Path(sys.argv[1]))

"""Bounded positive-only preview. The paired V10 result remains authoritative."""
from pathlib import Path
from unittest.mock import patch
import hashlib,sys,json,csv,os,copy
from . import stream_gpu as base
from .stream_core import eligible
from .stream_gpu import camera,VISION,D,HASH,digest,read,require,canonical,now

def run(out):
    camera.offline()
    require(len(os.sched_getaffinity(0))<=5,'CPU')
    require(digest(D/'gpu.jsonl')==HASH[D/'gpu.jsonl'],'reference')
    gpu=read(D/'gpu.jsonl')
    pairs,_=camera.batches()
    net,warm,meta=camera.setup(VISION)
    import torch,overlap9 as v
    with torch.inference_mode():
        for pair in warm:net.eval(pair)
        torch.cuda.synchronize()
    meta.pop('warmup')
    meta.update(code=digest(Path(__file__)),runner=digest(Path(base.__file__)),manifest=camera.f.MANIFEST,
                cpu=sorted(os.sched_getaffinity(0)),reference=HASH[D/'gpu.jsonl'])
    with (out/'限时启动.json').open('x') as fp:json.dump(meta,fp,indent=2)
    preview=[];pending=False;blocked=True
    schedule=camera.schedule
    def capture_clock(rx,base):
        nonlocal shift
        shift=base-min(min(r) for r in rx)
        return schedule(rx,base)
    shift=None
    def hint(model,_,item):
        nonlocal pending
        if pending:return None
        pending=True
        im,m=item
        side=int(m['camera'][-1])//2
        start=now()
        due=pairs[m['sequence']][side]['host_rx_mono_ns']
        elapsed=start-shift-due
        if not eligible(elapsed,blocked):
            preview.append(dict(seq=m['sequence'],side=side*2,begin_ns=start,at_ns=start,alarm=0,person=0,
                                signature='',elapsed_ns=elapsed,blocked=int(blocked)))
            return
        # Reuse the exact fixed shape, populate both slots with the SAME already decoded image.
        # Never read the pending peer or update the authoritative tracker.
        sm=v.cv2.resize(im,v.SIZE,interpolation=v.cv2.INTER_AREA)
        lg,bb,maps,attr,_,_=model.batch([sm,sm]+v.reflect([sm,sm]),model.main)
        old=v.decode(lg,bb,model.enc.ids,v.CLASSES,.18,8)
        maps=maps.float().cpu().numpy()
        attr=attr.float().cpu().numpy()
        props=next(v.merged([(old[j],maps[j],attr[side],[]) for j in (side,side+2)]))
        lane=v.Rigid(model.screen.opt)
        lane.tracks=copy.deepcopy(model.lane.tracks)
        lane.last=copy.deepcopy(model.lane.last)
        # No replay of unobserved legacy state. Skip extra advisory if legacy appeared.
        require(not model.lane.legacy,'legacy not eligible')
        result=lane.one((im,m['camera'],m['pts'],m['boot_id']),props)
        require(not result['fallback'],'fallback preview not eligible')
        decision=camera.f.anonymous(result['tuned'])
        at=now()
        preview.append(dict(seq=m['sequence'],side=side*2,begin_ns=start,at_ns=at,
                       alarm=int(decision['alarm']),person=int(bool(decision['near'] or decision['uncertain'])),
                       signature=hashlib.sha256(canonical(decision).encode()).hexdigest(),elapsed_ns=elapsed,blocked=int(blocked)))
    def later(model,pair,_):
        nonlocal pending,blocked
        pending=False
        preview[-1]['pair_start_ns']=now()
        full=model.eval(pair)
        blocked=any(r[1]['alarm'] for r in full)
        return full
    with patch.object(camera,'schedule',capture_clock),patch.object(base,'first',hint),patch.object(base,'complete',later),(out/'限时复判.csv').open('x') as fp:
        base.play('oneBounded',pairs,gpu,net,None,fp)
    with (out/'限时预警.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(preview[0]))
        w.writeheader();w.writerows(preview)
if __name__=='__main__':run(Path(sys.argv[1]))

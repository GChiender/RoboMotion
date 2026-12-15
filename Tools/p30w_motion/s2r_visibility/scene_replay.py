"""Replay frozen V10 to read decision provenance. Collect anonymous branch data only."""
from pathlib import Path
import sys,json
from s2r_recovery.alarm_sample import require,read,camera,VISION,digest
from .scene_core import reason_mask as flags
D=VISION/'本台图像时序01'
HASH={D/'gpu.jsonl':'c0f39ce2c84a1998c77399f79029a7b45800bc94deb60787012d62a985e0e616'}

def run(dest):
    camera.offline()
    require(digest(D/'gpu.jsonl')==HASH[D/'gpu.jsonl'],'tape')
    gpu=read(D/'gpu.jsonl')
    pairs,hashes=camera.batches()
    print('hashed',len(hashes),flush=True)
    net,warm,meta=camera.setup(VISION)
    from policy10 import Patrol10
    net.fresh()
    policy=Patrol10()
    for pair in warm:
        for (im,_),x in zip(pair,net.eval(pair),strict=True):policy.process(im,*x)
    net.fresh()
    policy=Patrol10()
    fn=net.lane.one
    rows=[]
    def inspect(frame,pred,*args,**kw):
        row=fn(frame,pred,*args,**kw)
        region=row['mask'][30:39,29:43]
        scene=row['tuned']['scene']
        stats.append(dict(prob=round(float(pred[2][1]),6),floor=int(region.sum()),box=int(scene['bbox_xyxy'] is not None),
            obstacle=int(scene['kind']=='obstacle'),fallback=int(row['fallback']),first=camera.f.anonymous(row['tuned'])))
        return row
    net.lane.one=inspect
    for seq in range(4473,5049):
        stats=[]
        pair=camera.f.decode(pairs[seq]);p=net.eval(pair)
        for (im,m),x,r,st in zip(pair,p,gpu[seq]['views'],stats,strict=True):
            ego,decision=policy.process(im,*x)
            require(seq==m['sequence']==gpu[seq]['seq'] and m['camera']==r['camera'] and r['sha256']==m['sha256'],'identity')
            signatures=[]
            for person,o in zip(decision['people'],decision['occupancy'],strict=True):
                ev=o.get('evidence') or {}
                signatures.append(dict(raw_motion=person.get('motion',{}).get('raw_velocity_px_s'),comp_motion=person.get('motion',{}).get('velocity_px_s'),status=o['status'],reason=o['reason'],side=int(bool(ev.get('side_clipped'))),
                               bottom=int(bool(ev.get('bottom_clipped')))))
            got=camera.f.anonymous(decision)
            first=st.pop('first')
            rows.append(dict(seq=seq,camera=m['camera'],sha256=m['sha256'],**st,
                 first=flags(first),full=flags(got),match1=first==r['first'],match2=got==r['full'],
                 occ=signatures,ego=int(ego['valid']),ego_match=int(ego['valid'])==int(r['ego_valid'])))
        if seq%100==0: print('D',seq,len(rows),flush=True)
    with dest.open('x') as f:
        json.dump(dict(lock=meta['frozen'],mjpg_manifest=camera.f.MANIFEST,code=digest(Path(__file__)),
                   rows=rows),f,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist())
    print('results',len(rows),sum(r['match1'] for r in rows),sum(r['match2'] for r in rows))
if __name__=='__main__':run(Path(sys.argv[1]))

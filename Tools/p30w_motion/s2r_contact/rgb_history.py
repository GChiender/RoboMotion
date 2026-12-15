"""Independent regression against old V10 outputs. Historical comparisons do not count as a field trial."""
from pathlib import Path
import json
from s2r_rgb import fresh
from s2r_rgb.inputs import PRED,sha,jsonl,lines,write,require
from s2r_recheck.rgb_delivery import FIELDS,identity
from .rgb_play import record

OLD='1c6057e2831d9cdd94d7c1941e8823a29fe82da4b0b69b62c65df5e8677e9aeb'


def compare_prediction(ref,prediction,fallback):
    return bool(ref['fallback'])==bool(fallback) and json.loads(json.dumps(prediction))==[ref['ego'],ref['V10']]


def compare_old(net,out,src):
    from policy10 import Patrol10
    from source import read
    import torch
    p=src/'old.jsonl'
    truth=fresh.V/'predictions.jsonl.gz'
    require(sha(p)==OLD and sha(truth)==PRED,'history reference')
    targets=iter(jsonl(truth))
    policy=Patrol10()
    net.fresh()
    tap=net.lane.one
    def hint(*args,**kw):
        result=tap(*args,**kw)
        first.append(fresh.anonymous(result['tuned']))
        return result
    net.lane.one=hint
    rows=[]
    batches=jsonl(p)
    for k,b in enumerate(batches):
        first=[]
        pair=[read(v['camera'],v['segment'],v['idx']) for v in b['views']]
        features=net.eval(pair)
        preds=[policy.process(im,*x) for (im,_),x in zip(pair,features,strict=True)]
        torch.cuda.synchronize()
        for (_,seen),v,feat,pred,early in zip(pair,b['views'],features,preds,first,strict=True):
            ref=next(targets)
            require(identity(seen,v) and all(ref[key]==val for key,val in seen.items()),'source')
            exact=compare_prediction(ref,pred,feat[0]['fallback'])
            q=fresh.anonymous(pred[1])
            rows.append(dict(batch=k,**{f:seen[f] for f in FIELDS},exact=exact,first_exact=early==v['first'],
                             detail_sha256=record(pred),ref_sha256=record([ref['ego'],ref['V10']]),
                             alarm=q['alarm'],near=q['near'],uncertain=q['uncertain'],
                             lost=bool(ref['V10']['alarm'] and not q['alarm'])))
        if k%500==0:print('old',k,'differences',sum(not x['exact'] for x in rows),flush=True)
    require(next(targets,None) is None and len(rows)==4222,'residual')
    dest=out/'old.jsonl'
    lines(dest,rows)
    result=dict(frames=len(rows),batches=len(batches),first_changes=sum(not x['first_exact'] for x in rows),
             differences=sum(not x['exact'] for x in rows),lost=sum(x['lost'] for x in rows),
             sha256=sha(dest),ref=PRED,schedule=OLD,code=sha(Path(__file__)))
    write(out/'old_summary.json',result)
    print('old summary',result,flush=True)

"""Require independent exposure, all three delays and the earlier ticket. No robot path."""
import math,sys
from pathlib import Path
from .scene import HERE,ARMS,IDS,PREVIOUS,scope,sha,load,require
from . import score,process
from s2r_newaisle import agent,closure

def proof(r):
    keys=['entry_raw_ms','peak_depth_mm','inside50_ms','body_before_ms','cmd_before_ms',
          'gap_mm','body_overlap_raw_ms','cmd_overlap_raw_ms']
    if not all(type(r.get(k)) in (float,int) and math.isfinite(r[k]) for k in keys):return False
    return (r['entry_raw_ms']>0 and r['gap_mm']>0 and r['peak_depth_mm']>=50-1.e-9 and r['inside50_ms']>=200
        and r['body_before_ms']>=500 and r['cmd_before_ms']>=500 and
        r['body_overlap_raw_ms']==r['cmd_overlap_raw_ms']==0 and type(r.get('qualified_depth')) is int and
        r['qualified_depth']==r.get('approved_old_rule')==1)

def gate(doc):
    site=doc['site']
    require(site in IDS and doc['signature']==process.signatures(),'changed source')
    original=load(PREVIOUS/'三组重评'/(site+'.json'))['evidence'][0]
    require(doc['result']==closure.merge(doc['group']) and site==doc['result']['site'],'unmatched ticket')
    cases=doc['checks']
    require([(x['arm'],x['distance']) for x in cases]==[(a,d) for a in ARMS for d in (1.4,1.2)],'incomplete')
    old=cases[::2];new=cases[1::2]
    for arm,u,v,k,r in zip(ARMS,old,new,['base','candidate','stress'],doc['group'],strict=True):
        require(u['site']==v['site']==site and u['trace']==original[k] and v['trace']==r['trace']
          and u['reference']==v['reference'] and r['accepted']==v['approved_old_rule'],'unmatched source')
        require(not proof(v) or (r['within_pose']==3 and r['home_truth_mm']<=80 and abs(r['home_truth_deg'])<=5),'wrong pose')
    order=dict(doc['result'])
    rejected=[v['arm'] for v in new if not proof(v)]
    order.update(old_approved=original['approved'],old_depth=int(all(map(proof,old))),legacy_new=order['approved'],
                 approved=int(not rejected),rejected='|'.join(rejected) or 'none')
    order['combined']=int(order['old_approved'] and order['old_depth'] and order['approved'])
    return order

def queue(sites,root=HERE,validate=True):
    def receipt(site):
        doc=load(root/'重评'/(site+'.json'))
        row=gate(doc)
        require(row['site']==site,'site')
        if validate:
            updated=score.evaluate(site)
            require(all(updated[k]==doc[k] for k in updated),'record changed')
        result=[dict(r) for r in doc['group']]
        # Feed a veto into the offline scheduler without changing the raw receipts.
        for r,o,n in zip(result,doc['checks'][::2],doc['checks'][1::2],strict=True):
            if not proof(o) or not proof(n) or not row['old_approved']:r['qualified']=0
        return result
    result=agent.dispatch('replay-queue',sites,receipt)
    result.update(rule='all 6 exposures; retain original review',simulation_only=True,field_authorized=False)
    return result

if __name__=='__main__':
    import json
    r=queue(sys.argv[1:])
    print(json.dumps(r,indent=2,ensure_ascii=False))
    sys.exit(0 if r['state']=='COMPLETED' else 3)

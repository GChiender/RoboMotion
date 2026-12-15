"""Execute one known virtual itinerary with the original offline LangGraph and verify its ledger."""
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import gzip,sys,json,tempfile
from . import queue as q,queue_check,decision
from .trial import OLD,load,read,sha

def simulate(site,case):
    q.need(site in q.SITES and case in ('nominal','link'),'unknown virtual mission')
    ref,_=decision.evidence(site)
    root=OLD.parent/'停车响应01'
    files={name:h for h,name in (line.split('  ',1) for line in (root/'SHA256SUMS').read_text().splitlines())}
    for name in ('queue/正式/设计.json','queue/正式/明细.csv'):
        q.need(sha(root/name)==files[name],'reference integrity')
    cfg=load(root/'queue/正式/设计.json')
    hashes=cfg.pop('hashes')
    cfg.pop('attachments')
    q.need(cfg==q.design(),'unmatched model or inputs')
    scene,legs=cfg['maps'][site],cfg['routes'][site]
    frozen,=[row for row in read(root/'queue/正式/明细.csv') if row['site']==site and row['case']==case]
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d);folder=tmp/site
        folder.mkdir()
        with redirect_stdout(sys.stderr):h=q.run((folder,scene,legs,case))
        q.need(h==hashes[cfg['jobs'].index([site,case])]==frozen['raw_sha256'],'trajectory drift')
        result=json.loads(gzip.decompress((folder/(site+'-'+case+'.json.gz')).read_bytes()))['result']
        with patch.object(q.ledger.route,'itinerary',lambda s: legs if s==scene else None):
            row=queue_check.check_one((tmp,scene,case,result))
        q.need(row['verified'] and result['status']==frozen['status'],'ledger')
        return dict(site=site,case=case,model='SE2',device=False,simulation_only=True,approved=False,
            status=result['status'],reason=result['reason'],route_review=ref['decision'],evidence_verified=True,
            receipts=row['receipts'],panels=row['panels'],stop_ms=row['stop_ms'],raw_sha256=h)

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('patrol U801 nominal | patrol U801 link')
    v=simulate(*sys.argv[1:])
    print(json.dumps(v,ensure_ascii=False))
    sys.exit(0 if v['status']=='COMPLETED' else 3)

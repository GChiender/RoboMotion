"""Connect ordered single-site replay to the campaign graph. No external I/O."""
import json,os
from s2r_interleave import queue as single
from .source import require
from .mission import drive

def execute(orders,allowed,fresh=None):
    require(orders and all(s in allowed and t in ('native','ahead','stall') for s,t in orders.items()),'unregistered')
    journal=fresh/'events.jsonl' if fresh else None
    def record(item):
        if journal:
            with journal.open('x' if item['step']==0 else 'a') as fp:
                print(json.dumps(item,ensure_ascii=False),file=fp)
                fp.flush()
                os.fsync(fp.fileno())
    def runner(site):
        tag=orders[site]
        receipt=single.execute({site:tag},allowed,fresh)
        require(not receipt.get('error') and len(receipt['results'])==1 and not receipt['live_provider'] and
                 not receipt['authorized'] and receipt['simulation'] and not receipt['device'],'single-site receipt')
        data=receipt['results'][0].copy()
        if tag!='native':
            r,stations=single.profile(tag,site)
            data.update(within_slots=[int(row['station']) for row in stations if int(row['within'])],
                photos=[row['photo'] for row in stations],return_mm=float(r['home_mm']) if r['home_mm'] else None,
                return_deg=float(r['home_deg']) if r['home_deg'] else None)
            require(not data['qualified'] or data['return_mm'] is not None and data['return_mm']<=80 and
                abs(data['return_deg'])<=5 and int(r['cross_covered'])==1,'missing return')
        else:data['pending_capture']=0
        return data
    report=drive(orders,runner,record)
    out=dict(report,model='C05_v100',planned=list(orders),orders=orders,profile='headstart',device=False,
          authorized=False,simulation=True,fresh=fresh is not None,live_provider=False,transit=False,
          shared_world=False,hardware_verified=False,cameras='counterfactual',model_calls='scripted',coordinator='LangGraph')
    if not out.get('error'):
        reference=single.execute(orders,allowed)
        require(not reference.get('error') and reference['state']==report['state'] and
             report['pending']==reference['pending'] and all(all(actual[k]==v for k,v in base.items())
               for base,actual in zip(reference['results'],report['results'],strict=True)),'queue disagrees')
    if fresh:
        require([json.loads(t) for t in journal.read_text().splitlines()]==out['events'],'journal')
        with (fresh/'receipt.json').open('x') as fd:print(json.dumps(out,indent=2,ensure_ascii=False),file=fd)
    return out

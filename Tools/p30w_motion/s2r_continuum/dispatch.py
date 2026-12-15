"""Cross-check every proposed receipt against actual traces before a transition."""
from s2r_interleave import queue as single
from s2r_headstart.mission import drive
from .permit import classify
from .core import require,sha,HERE
import json,os

def execute(orders,allowed,fresh=None):
    require(orders and all(s in allowed and t in ('edge','over','fresh') for s,t in orders.items()),'unregistered')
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
        d=receipt['results'][0].copy()
        r,stations=single.profile(tag,site)
        slots=[int(row['station']) for row in stations if int(row['within'])]
        n=len(stations)+int(r['pending_capture'])
        _,review,missing=classify(slots,int(r['pending_capture']),n)
        source=(fresh or HERE)/('实跑'+tag)/'试验/pauseC/4/ok'/site
        folder=(source/r['source']).parent
        images=[sha(folder/('station%d.png'%i)) for i in range(1,n+1)]
        require(images[:len(stations)]==[v['photo'] for v in stations]
                and len(list(folder.glob('station*.png')))==n,'station photos')
        d.update(within_slots=slots,photos=images,unconfirmed=review,not_taken=missing,
            return_mm=float(r['home_mm']) if r['home_mm'] else None,
            return_deg=float(r['home_deg']) if r['home_deg'] else None)
        require(not d['qualified'] or (not review and not missing and d['return_mm'] is not None and d['return_mm']<=80 and
                abs(d['return_deg'])<=5 and int(r['cross_covered'])==1),'return and photo status')
        return d
    report=drive(orders,runner,record)
    out=dict(report,model='C05_v100',planned=list(orders),orders=orders,profile='continuum',device=False,
          authorized=False,simulation=True,fresh=fresh is not None,live_provider=False,transit=False,
          shared_world=False,continuous_clock=False,hardware_verified=False,cameras='counterfactual',
          model_calls='scripted',coordinator='LangGraph')
    if not report.get('error'):
        reference=single.execute(orders,allowed)
        require(not reference.get('error') and reference['state']==report['state'] and
             report['pending']==reference['pending'] and all(all(actual[k]==v for k,v in base.items())
               for base,actual in zip(reference['results'],report['results'],strict=True)),'queue disagrees')
    if fresh:
        require([json.loads(t) for t in journal.read_text().splitlines()]==out['events'],'journal')
        with (fresh/'receipt.json').open('x') as fd:print(json.dumps(out,indent=2,ensure_ascii=False),file=fd)
    return out

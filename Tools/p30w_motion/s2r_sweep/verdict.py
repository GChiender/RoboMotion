"""Check every planned case, with a second reconstruction from the original poses."""
from pathlib import Path
import sys,statistics
import numpy as np
from s2r_passage.verdict import read,report,scenarios
from .study import SITES,HOME,X,require,load,sha
from .audit import save,admit,envelope,yaw


def gate(rows):
    keys={'avoid_'+k[0] for k in scenarios('avoid')}
    if (len(rows)!=len(keys) or {r['kind'] for r in rows}!=keys or
        len({r['site'] for r in rows})!=1 or any(r['plan']!='buffer' for r in rows)):
        return 'INCOMPLETE'
    bad={r['kind'] for r in rows if str(r['chosen'])!='1'}
    if 'avoid_clear' in bad:return 'EMPTY'
    if bad-{'avoid_right','avoid_left'}:return 'LANE'
    if bad:return 'UNMARKED'
    return 'OFFLINE_ONLY'


def replay(src,cfg,r):
    f=src/r['source']
    s=r['site']
    require(f.resolve()==f and sha(f)==r['trace'],'trace')
    with np.load(f,allow_pickle=False) as z:
        q=np.vstack([z['warm'][-1,:7],z['plant'][:,:7]])
    swept=envelope.sweep(q,x=X,low=3.6,high=7.6)
    dist=envelope.static_clearance(q,cfg['maps'][s],radius=.67)
    mm=float(np.linalg.norm(q[-1,:2]-HOME))*1000.
    deg=float(np.rad2deg(yaw(q[-1])))
    chosen=admit(int(r['usable']),swept['clear'],mm,deg,dist['distance_m'])
    require(r['windows']==str(swept['windows_ms']) and int(r['swept'])==swept['clear'] and
        float(r['margin_m'])==swept['margin_m'] and float(r['fixed_m'])==dist['distance_m'] and
        int(r['end_ms'])==(len(q)-1)*20 and deg==float(r['heading_deg']) and
        abs(mm-float(r['home_mm']))<1.e-7 and int(r['chosen'])==chosen,'geometry '+str(f))


def metrics(rows):
    return dict(**report(rows),**{k:sum(int(r[k]) for r in rows) for k in ['swept','docked','chosen']},
        worst_yaw=max(abs(float(r['heading_deg'])) for r in rows),
        worst_mm=max(float(r['home_mm']) for r in rows),least_fixed_m=min(float(r['fixed_m']) for r in rows),
        least_margin_m=min(float(r['margin_m']) for r in rows))


def evaluate(root,out,src):
    groups=[];dispatch=[];pairs=[];routes=[];by={}
    sites={r['site']:r for r in read(src/'地图/布局.csv')}
    require(tuple(sites)==SITES,'layout order')
    for plan,folder,n in [('standard','原带',32),('buffer','宽带',224)]:
        design=load(src/folder/'设计.json')
        rows=read(root/(folder+'核验')/'任务.csv')
        require(len(rows)==len(design['jobs'])==n and not design['rejected'] and
                design['layout']==plan and design['maps']==load(src/'地图/地图.json'),'plan')
        for r,(s,k,a) in zip(rows,design['jobs'],strict=True):
            require((r['site'],r['kind'],r['arm'],r['plan'])==(s,k,a,plan) and
                r['truncated']=='0' and r['source'].startswith(folder+'/'+k+'/'+a+'/'),'job')
            replay(src,design,r)
            dispatch.append(dict(plan=plan,site=s,kind=k,provider=r['provider'],started=1,trace=r['trace'],
                    outcome=r['result'],usable=r['usable'],chosen=r['chosen'],device=0))
            by[plan,s,k]=r
        for cohort in ['all',*sorted({r['cohort'] for r in sites.values()})]:
            batch=[r for r in rows if cohort=='all' or sites[r['site']]['cohort']==cohort]
            for phase in ('empty','lane','unmarked','all'):
                for speed in (['any','0.8','1.25'] if phase=='lane' else ['any']):
                    subset=[r for r in batch if (phase=='all' or r['phase']==phase) and (speed=='any' or r['speed']==speed)]
                    if subset:groups.append(dict(plan=plan,cohort=cohort,phase=phase,speed=speed,**metrics(subset)))
    require(len(by)==256,'unique')
    for site,c in sites.items():
        a,b=[by[plan,site,'avoid_clear'] for plan in ('standard','buffer')]
        pairs.append(dict(site=site,cohort=c['cohort'],before=a['trace'],after=b['trace'],
            plan_extra_m=float(c['buffer_m'])-float(c['standard_m']),
            actual_extra_m=float(b['length_m'])-float(a['length_m']),extra_ms=int(b['end_ms'])-int(a['end_ms']),
            swept_before=a['swept'],swept_after=b['swept'],margin_before=a['margin_m'],margin_after=b['margin_m'],
            approved_before=a['chosen'],approved_after=b['chosen']))
        bundle=[r for (p,s,k),r in by.items() if p=='buffer' and s==site]
        reason=gate(bundle)
        require(reason!='INCOMPLETE','missing')
        routes.append(dict(site=site,cohort=c['cohort'],decision=reason,device=0,approved=int(reason=='OFFLINE_ONLY'),
          result='OFFLINE_ONLY' if reason=='OFFLINE_ONLY' else 'REVIEW',**metrics(bundle)))
    out.mkdir()
    for name,data in [('调度',dispatch),('路线',routes),('配对',pairs),('分组',groups)]:save(out,name,data)
    for g in groups:
        if g['cohort']=='all':
            print(*(g[k] for k in ('plan','phase','speed','runs','returned','usable','swept','docked','chosen','entered','still','overlap','intersect','outside')))
    print('pass',sum(r['approved'] for r in routes),'time ms',statistics.median(r['extra_ms'] for r in pairs))


if __name__=='__main__':evaluate(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3] if len(sys.argv)>3 else sys.argv[1]))

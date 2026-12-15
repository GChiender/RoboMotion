"""Index all fixed and changed direct-route cases. Pair identical, unmodified routes by digest."""
from pathlib import Path
from collections import Counter
import sys
from .aim_run import ALL,BASE,DEV,require,read,load,write,sha
from .aim_check import rank
from s2r_refuge.audit import save

def run(root,out):
    dev=read(root/'dev任务.csv')
    rem=read(root/'test任务.csv')
    ext=read(root/'extended任务.csv')
    require(rank(dev)==load(root/'选择.json') and rank(dev)['choice']=='yaw','selection')
    spec=load(root/'延长/设计.json')['maps']
    require((len(dev),len(rem),len(ext))==(8,34,20),'batch')
    sources={('base',r['site'],r['kind']):dict(r,stage='prior',old='1') for r in read(BASE/'核验/任务.csv') if r['layout']=='new' and r['branch']=='direct'}
    for r in dev+rem:
        if r['mode']=='base':require(sources['base',r['site'],r['kind']]['trace']==r['trace'],'original fingerprint')
        sources[r['mode'],r['site'],r['kind']]=r
    moved={(r['mode'],r['site'],r['kind']):r for r in ext}
    combined=[]
    for site in ALL:
        for case in (['direct_clear','direct_plus','direct_minus'] if site in DEV else ['direct_clear']):
            for mode in ('base','yaw'):
                key=mode,site,case
                original=sources[key]
                changed=spec[site]['changed']
                require((key in moved)==bool(changed),'scope')
                adjusted=moved.get(key,original)
                if changed:require(adjusted['old_trace']==original['trace'],'pair')
                rows=dict(site=site,kind=case,mode=mode,new_design=changed,selection=' / '.join(spec[site]['reasons']))
                for name,r in [('original',original),('extended',adjusted)]:
                    f={'prior':BASE/'巡检','extended':root/'延长'/mode,'dev':root/mode,'test':root/mode}[r['stage']]
                    trace=next((f/case/'lookout').rglob(site+'_sr9_flat_clean/trace.npz'))
                    require(sha(trace)==r['trace'],'hash')
                    plan=load(trace.with_name('review.json'))
                    margin=min(5.-x['result']['error_deg']-x['result']['yaw_pad_deg'] for x in plan['geometry'])
                    rows.update({name+'_'+c:r[c] for c in ('stage','trace','reason','signed','strict','usable','overlap_ms','end_ms','home_mm')})
                    rows[name+'_min_deg']=margin
                combined.append(rows)
    save(out,'末段对照',combined)
    summary=[]
    for mode in ('base','yaw'):
        for arm in ('original','extended'):
            for phase in ('dev','rest','cross'):
                subset=[r for r in combined if r['mode']==mode and ('cross' if r['kind']!='direct_clear' else 'dev' if r['site'] in DEV else 'rest')==phase]
                key=lambda col:arm+'_'+col
                val=lambda col:sum(int(r[key(col)]) for r in subset)
                stats=dict(mode=mode,arm=arm,phase=phase,n=len(subset),strict=val('strict'),passed=val('usable'),signed=val('signed'),
                    min_degree=min(r[key('min_deg')] for r in subset),total_ms=val('end_ms'),
                    overlap=max(float(r[key('overlap_ms')]) for r in subset),
                    rejected=' '.join(r['site']+'/'+r['kind'] for r in subset if r[key('strict')]=='0'))
                summary.append(stats)
                print(*stats.values())
    save(out,'分组',summary)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))

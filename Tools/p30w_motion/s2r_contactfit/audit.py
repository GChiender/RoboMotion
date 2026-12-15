"""Join per-site attestations to the original route, sensor trace and row-level evidence."""
from s2r_horizon.tail import m,read,csv_out,require,sys,np,Path
from s2r_horizon.patrol import SITES


def evidence(x,y):
    keys=('site','model','steps','tasks','signed','trace','reason','strict','end_ms','resumes','layout')
    q=x.get('summary',{})
    require(x.get('mode')=='gpt' and x.get('arm')=='base' and x.get('offline') is True
        and x.get('matching') is True and all(k in q and k in y and str(q[k])==y[k] for k in keys),'receipt')
    require(x['status']==('完成' if q['strict'] else '待复核'),'status')
    return q


def mirror(site,items,rows):
    ref=[r for r in rows if r['site']==site]
    require(len(items)==len(ref),'counts '+site)
    for x,r in zip(items,ref):
        require(set(x)==set(r)-{'method','cohort'},'schema')
        for k,v in x.items():
            if k=='action':v=v.replace('-gpt:', '-hybrid:')
            require(('' if v is None else str(v))==r[k],site+' '+k)


def main(o,d):
    a=o/'视觉/跨步复核01/核验'
    take=lambda tag:[r for r in read(a/(tag+'.csv')) if r['model']=='sr9' and r['method']=='base']
    tasks=take('任务');acks=take('回执');photos=take('点检');restart=take('恢复')
    require(len(tasks)==len(SITES)==len({v['shape'] for v in tasks})==124,'geometry')
    results=[]
    for site in SITES:
        src=d/'调度'/site
        ref,=[r for r in tasks if r['site']==site]
        x=m.load(src/'验收.json');q=evidence(x,ref)
        for key,tab in [('acks',acks),('photos',photos),('releases',restart)]:mirror(site,x[key],tab)
        trace=o/ref['path']
        g=m.load(src/'result.json'); h=m.load(trace.parent.parent/'result.json')
        require(g['attempts']==['OK'] and h['attempts']==['TIMEOUT','OK'] and
                g['mode']=='gpt' and h['mode']=='hybrid','scripts')
        require(m.sha(trace)==g['npz']==h['npz']==q['trace'] and g['map_sha']==h['map_sha']==ref['shape']
                and g['panel']==m.sha(src/'panel.jsonl'),'provenance')
        require(all(g[key]==h[key] for key in ('site','n','acks','end','outcome','ms','lights')),'task')
        with np.load(src/'actions.npz') as z:
            require(z['log'].shape==(q['end_ms']//20,8) and np.isfinite(z['log']).all(),'log')
        results.append(dict(site=site,layout=q['layout'],cohort=ref['cohort'],map_sha=g['map_sha'],
                trace=g['npz'],path=ref['path'],status=x['status'],reason=q['reason'],strict=q['strict'],
                tasks=q['tasks'],steps=q['steps'],photos=len(x['photos']),signed=q['signed'],acks=len(x['acks']),
                releases=len(x['releases']),end_ms=q['end_ms'],hybrid_tries=len(h['attempts']),gpt_tries=len(g['attempts']),
                actions=m.sha(src/'actions.npz'),receipt=m.sha(src/'验收.json')))
    csv_out(d/'调度复核.csv',results)
    for k in ['strict','steps','tasks','signed','photos','acks','releases','end_ms']:
        print(k,sum(r[k] for r in results))

if __name__=='__main__':main(*map(Path,sys.argv[1:]))

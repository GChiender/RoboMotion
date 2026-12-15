"""Extend the reviewed map book with U schedules and paired dynamics. Standalone, no network."""
from .trial import HERE,OLD,require,read,load,Path,sha
from .decision import PIN,SITES,FULL
from s2r_coast import atlas as prior
import sys,json

def render(root):
    require(sha(root/'SHA256SUMS')==PIN,'sealed inputs')
    digests={n:h for h,n in (x.split('  ',1) for x in (root/'SHA256SUMS').read_text().splitlines())}
    def path(k):
        f=root/k
        require(f.resolve()==f and digests[k]==sha(f),k)
        return f
    records=prior.collect()
    scenes=load(path('地图/地图.json'))
    index=read(path('地图/目录.csv'))
    plans=read(path('地图/分段.csv'))
    meta=prior.by_site(read(path('地图/布局.csv')),set(SITES))
    states=prior.by_site(read(path('汇总/调度.csv')),set(SITES))
    scores=read(path('汇总/总表.csv'))
    flat=read(path('queue/正式/明细.csv'))
    require(len(index)==352 and len(set(r['grid_cm'] for r in index))==352 and
            all(all(a[k]==b[k] for k in b) for a,b in zip(records,index[:320],strict=True)),'index')
    for key,r in zip(SITES,index[320:],strict=True):
        scene=scenes[key]
        require(key==r['site']==scene['id'] and prior.old.footprint(scene)==r['grid_cm'],'map')
        plan=prior.old.assemble([b for b in plans if b['site']==key],scene,meta[key],'buffer')
        geometry={k:scene[k] for k in ('size','boxes','points','start')}
        group=[x for x in scores if x['site']==key and x['strategy']=='long']
        empty,=[x for x in group if x['phase']=='empty']
        link,=[x for x in flat if x['site']==key and x['status']=='REVIEW']
        require(any(x['site']==key and x['status']=='COMPLETED' and x['panels']=='3' for x in flat),'flat')
        d=states[key]
        require(len(group)==int(d['tests']) and int(d['passed'])==sum(int(x['chosen']) for x in group)
                and d['device']==d['sim_candidate']=='0' and d['decision'] in ('EMPTY_ONLY','UNMARKED'),'status')
        trial=dict(mm=round(float(empty['home_mm']),2),deg=round(float(empty['heading_deg']),2),
                   lag=int(max(float(x['overlap_ms']) for x in group)),stop=int(link['stop_ms']))
        records.append(dict(**r,**geometry,en=prior.ENGLISH[r['family']],routes=dict(buffer=plan),trial=trial,
            dispatch=dict(tests=len(group),passed=int(d['passed']),decision=d['decision'])))
    data=json.dumps(records,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    return Path(__file__).with_name('atlas.html').read_text().replace('__SCENES__',data)

if __name__=='__main__':
    page=render(OLD.parent/'停车响应01')
    with Path(sys.argv[1]).open('x') as fh:fh.write(page)

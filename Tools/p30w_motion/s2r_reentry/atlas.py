"""Small offline atlas of the 96 standard candidates and all 40 held-layout missions."""
import json,sqlite3,sys,base64
from contextlib import closing
from pathlib import Path
import numpy as np
from .context import HERE,load
from s2r_frontier.bundle import require,sha

def check(site,cases):
    want={'left','right','clear'} if site.startswith('U') else {
        'early_forecast','early_reference','late_forecast','late_reference','clear_forecast'}
    require(len(cases)==len(want) and set(cases)==want,'invalid map cases')

def encode(data):
    return json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')

def indices(n):
    require(n>0,'no post-warmup data')
    return list(range(0,n-1,10))+[n-1]

def pack(root,r):
    path=root/r['path']
    require(path.resolve()==path and path.is_relative_to(root) and sha(path)==r['trace'],'trajectory')
    review=path.with_name('review.json')
    case=path.parent.parent/'case.json'
    require(sha(review)==r['log'] and load(case)['decision']==r['log'],'decisions')
    shots=sorted(path.parent.glob('station*.png'))
    require([sha(f) for f in shots]==load(case)['lights'] and len(shots)==r['panels'],'pictures')
    journal=load(review);points=[]
    for f,c in zip(shots,journal['checks'],strict=True):
        require(c['predicted']==c['expected']=='normal' and f.name=='station'+str(c['station'])+'.png','check')
        points.append([c['station'],c['ms'],c['predicted'],base64.b64encode(f.read_bytes()).decode('ascii')])
    with np.load(path) as z:
        pos=z['plant'][:,:2]
        require(len(pos)*20==r['end_ms'],'clock')
        xy=np.rint(pos[indices(len(pos))]*1000).astype(int).tolist()
    return dict(xy=xy,stations=points,**{k:r[k] for k in (
        'provider','reason','end_ms','signed','steps','trace','home_mm','heading_deg','passed',
        'upstream_fixed_ms','body_fixed_ms','kind','entry_ms','body_overlap_ms')})

def collect(db,root):
    db.row_factory=sqlite3.Row
    result={}
    for name,source,query in [
        ('standard','视觉/接近视野01/三维/设计.json',"select * from reentry_brakes where mode='long'"),
        ('early_forecast','视觉/转向再入01/留出/设计.json',"select * from reentry_patrol where cohort='held'")]:
        p=root/source
        require(db.execute('select sha256 from files where path=?',(source,)).fetchone()[0]==sha(p),'maps')
        cfg=load(p)['cases'][name]['cfg']
        for r in db.execute(query+' order by site,batch,kind'):
            s=r['site'];m=cfg['maps'][s]
            info=result.setdefault(s,dict(title=m['label'],family=m['family'],start=m['start'],
                boxes=m['boxes'],points=m['points'],size=m['size'],items={}))
            key=r['kind'][6:] if name=='standard' else r['batch']
            require(key not in info['items'] and m['size']==[16.4,11.2],'map identity')
            info['items'][key]=pack(root,r)
    require(len(result)==40,'maps')
    for site,data in result.items():check(site,data['items'])
    return result

def render(root,page):
    index=HERE/'巡检.sqlite3'
    require(sha(index)=='c3a9005ea56583b1318ccc63d04fb6b02733b80a8c9d076d053d2ac5b6530311','catalog')
    with closing(sqlite3.connect(index.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        data=collect(db,root)
    template=Path(__file__).with_suffix('.html').read_text()
    require(template.count('__DATA__')==1,'template')
    with page.open('x') as stream:stream.write(template.replace('__DATA__',encode(data)))
    print('atlas',len(data),sha(page))
def rebuild(root,page):
    """Get the two designs and all 136 selected traces directly from the local object store."""
    from tempfile import TemporaryDirectory
    from s2r_frontier.bundle import safe_copy
    from s2r_impact import archive_local as archive
    from unittest.mock import patch
    from s2r_clearview.catalog import ROOT as previous
    from .catalog import ROOT
    from s2r_clearview.context import HERE as old
    backup=root/'备份'
    needed={'视觉/接近视野01/三维/设计.json','视觉/转向再入01/留出/设计.json'}
    with closing(sqlite3.connect((HERE/'巡检.sqlite3').as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        for path,n in db.execute("select path,panels from reentry_patrol where cohort='held' union all select path,panels from reentry_brakes where mode='long'"):
            p=Path(path)
            needed.update([path,str(p.with_name('review.json')),str(p.parent.parent/'case.json')])
            needed.update(str(p.with_name('station'+str(i+1)+'.png')) for i in range(n))
    count=len(needed)
    with TemporaryDirectory(prefix='atlas-restore-') as folder:
        dest=Path(folder)
        for a,tree in ((old,previous),(HERE,ROOT)):
            anchor=load(a/'锚点.json')
            batch=backup/'仿真增量'/anchor['version']
            require(sha(batch/'仿真索引.json')==anchor['index_sha256'],'index')
            with patch.object(archive,'ROOT',tree):
                items,rows=archive._records(backup,batch)
            objects={k:p for p,k in rows}
            for item in items:
                name=item['source']
                if name not in needed:continue
                require((dest/name).resolve().is_relative_to(dest),'source path')
                safe_copy(objects[item['destination']],dest/name)
                needed.remove(name)
        require(not needed,'incomplete backup')
        render(dest,page)
        print('restored paths',count)

if __name__=='__main__':
    fun=rebuild if sys.argv[1]=='rebuild' else render
    fun(*map(Path,sys.argv[2:]))

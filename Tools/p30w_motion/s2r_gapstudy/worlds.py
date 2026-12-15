"""Ground every simulation environment in the archived geometry and its source."""
import sqlite3,json,sys
from pathlib import Path
from contextlib import closing
from hashlib import sha256
from s2r_clearview.atlas import normalized,footprint,local,digest,require
from s2r_unified.audit import save
from .trial import run,HERE

DB='74879977ff261ff0f4ef191d0d81984605fe6336cb76677b2d213fca2af9a93b'
ORIGINS={
 'clearview_atlas':(None,None),
 'reentry_maps':('转向再入01/留出/设计','early_forecast'),
 'earlystop_maps':('预警撤权01/净空/设计','return_early_direct'),
 'jointpatrol_maps':('联合巡检01/地图',None),
 'unseen_rooms':('陌生地图01/后向时刻',None),
 'foresight_rooms':('巡检预判01/全部地图',None),
 'station_rooms':('逐站复核01/布局冻结',None),
 'aisle_layouts':('新通道01/新布局',None)}

def signature(scene):
    return sha256(json.dumps(normalized(scene),default=str,separators=(',',':')).encode()).hexdigest()

def collect():
    archive=run.HOME/'巡检.sqlite3'
    require(digest(archive)==DB,'source index')
    cache={};rooms={};summary=[]
    with closing(sqlite3.connect(archive.as_uri()+'?immutable=1&mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        for table,(src,group) in ORIGINS.items():
            for r in db.execute('SELECT * FROM '+table+' ORDER BY site'):
                site=r['site']
                file='视觉/'+src+'.json' if src else r['map_source']
                if file not in cache:
                    path=local(file)
                    h,=db.execute('SELECT sha256 FROM files WHERE path=?',(file,)).fetchone()
                    require(digest(path)==h,'changed source '+file)
                    raw=json.loads(path.read_text())
                    if group:raw=raw['cases'][group]['cfg']
                    cache[file]=(h,raw['maps'] if src else raw.get('sites',raw))
                h,bank=cache[file]
                scene=bank[site]
                require(site not in rooms and scene['family']==r['family'] and scene['label']==r['label']
                    and scene.get('id',site)==site and footprint(scene)==r['grid_cm'] and
                    signature(scene)==r['shape_sha256'],'geometry '+site)
                rooms[site]={k:scene[k] for k in ('size','boxes','start','points')}
                summary.append(dict(site=site,label=r['label'],family=r['family'],cohort=table,
                    grid_cm=r['grid_cm'],shape=r['shape_sha256'],source=file,sha256=h,
                    width=scene['size'][0],height=scene['size'][1],obstacles=len(scene['boxes']),
                    checkpoints=len(scene['points']),new_runs=4 if site in run.SITES else 0))
    require(len(rooms)==len({r['grid_cm'] for r in summary})==len({r['shape'] for r in summary})==532,'coverage')
    return summary,rooms

def export(dest):
    data,rooms=collect()
    dest.mkdir()
    save(dest,'场景',data)
    with (dest/'几何.json').open('x') as f:json.dump(rooms,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    print(len(rooms),len(set(r['family'] for r in data)),len(set(r['source'] for r in data)))

if __name__=='__main__':export(Path(sys.argv[1]))

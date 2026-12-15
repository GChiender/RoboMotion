"""Join series_worlds to the archived sources. No SQL writes or implicit database creation."""
import csv,json,sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from s2r_clearview.atlas import local,digest,footprint,normalized,require

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_endtour/atlas'
GEOMETRY=HERE.parents[1]/'task_p30w_s2r_gapstudy/main/建模/几何.json'
INDEX=HERE.parents[1]/'task_p30w_s2r_sameworld/main/巡检.sqlite3'
DATABASE='2af42d4dd3325fb79f13a94fcc710c7432bd5b705541c9afcd424d698b7c9620'
GROUP={'reentry_maps':'early_forecast','earlystop_maps':'return_early_direct'}

def compact(scene):return {k:scene[k] for k in ('size','boxes','start','points')}

def verify_scene(r,scene,saved):
    shape=sha256(json.dumps(normalized(scene),default=str,separators=(',',':')).encode()).hexdigest()
    require(r['label']==scene['label'] and r['family']==scene['family'] and scene.get('id',r['site'])==r['site']
      and r['grid_cm']==footprint(scene) and r['shape']==shape and compact(scene)==saved and
      [r['width'],r['height']]==scene['size'] and r['obstacles']==len(scene['boxes'])
      and r['checkpoints']==len(scene['points'])==3,'source drift')

def load():
    require(digest(INDEX)==DATABASE,'prior database')
    files={}
    with closing(sqlite3.connect(INDEX.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        db.row_factory=sqlite3.Row
        db.execute('pragma query_only=ON')
        rows=[dict(r) for r in db.execute('''SELECT g.* FROM series_worlds s JOIN gap_layouts g
          ON g.site=s.site AND g.label=s.label AND g.family=s.family AND g.grid_cm=s.grid_cm
          AND g.shape=s.shape_sha256 AND g.cohort=s.cohort AND g.checkpoints=s.checkpoints
          AND g.width=s.width AND g.height=s.height AND g.obstacles=s.obstacles
          JOIN files f ON g.source=f.path AND f.sha256=g.sha256 ORDER BY s.site''')]
        require(len(rows)==db.execute('SELECT count(*) FROM series_worlds').fetchone()[0]==532,'roster')
        require(all(len({r[k] for r in rows})==532 for k in ('site','grid_cm','shape'))
                and len(set(r['family'] for r in rows))==123,'uniqueness')
        stamp,=db.execute("SELECT sha256 FROM files WHERE path='视觉/板端时差01/建模/几何.json'").fetchone()
        require(digest(GEOMETRY)==stamp,'archive shape')
    rooms=json.loads(GEOMETRY.read_text())
    require(set(rooms)=={r['site'] for r in rows},'missing geometry')
    for r in rows:
        file=r['source']
        if file not in files:
            path=local(file)
            require(digest(path)==r['sha256'],'original map hash')
            data=json.loads(path.read_text())
            if r['cohort'] in GROUP:data=data['cases'][GROUP[r['cohort']]]['cfg']
            files[file]=data.get('maps',data.get('sites',data))
        verify_scene(r,files[file][r['site']],rooms[r['site']])
        del r['new_runs']
    require(len(files)==15,'source count')
    return rows,rooms

def read(folder,name):
    with (folder/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def save(folder,name,rows):
    require(bool(rows),'empty evidence')
    with (folder/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def write(path,data):
    with path.open('x') as f:json.dump(data,f,allow_nan=False,sort_keys=True,indent=1,ensure_ascii=False)

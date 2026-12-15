"""Materialize searchable 60-map patrol evidence without any data transport."""
from pathlib import Path
import sqlite3,sys,json
import numpy as np
from s2r_contact.catalog import relative,require,sha,load,read
from s2r_clock.catalog import table
from s2r_jointloop.catalog import put

HERE=Path(__file__).parent
TREE=Path('视觉/全图制动01')
sources=dict(sites='跨模型.csv',limit_events='逐轮限幅.csv',before_switch='切换前.csv',crossing='clean/制动对照.csv',
             crossing_audit='停稳复算.csv',failure='loss/故障.csv',failure_audit='故障复算.csv')

def build(source,out):
    db=out/'巡检.sqlite3'
    require(not db.exists(),'existing db')
    records={}
    for line in (source/'SHA256SUMS').read_text().splitlines():
        h,rel=line.split('  ',1)
        path=relative(rel)
        require(path not in records and (source/path).resolve().is_relative_to(source.resolve())
                and not (source/path).is_symlink() and sha(source/path)==h,'source mismatch')
        records[path]=h
    require({p.relative_to(source) for p in source.rglob('*') if p.is_file()}==set(records)|{Path('SHA256SUMS')},'extra files')
    with sqlite3.connect(db) as cx:
        for name,key in sources.items():table(cx,source/key,name)
        put(cx,'artifact',[dict(path=str(path),sha256=h) for path,h in records.items()])
        cx.executescript("""
        CREATE UNIQUE INDEX ux_sites ON sites(id);
        CREATE UNIQUE INDEX ux_control ON crossing(id,model);
        CREATE UNIQUE INDEX ux_cf ON crossing_audit(id,model);
        CREATE UNIQUE INDEX ux_loss ON failure(id,model,mode,brake);
        CREATE UNIQUE INDEX ux_proof ON failure_audit(file,brake);
        CREATE VIEW runs AS SELECT a.id,a.label,s.family,a.model,a.mode,a.brake,a.withdrawn,
        a.lag_ms,a.zero_ms,a.settle_ms,b.final_confirmation,b.final_pad,b.still_broken,a.peak,a.over,
        a.extent_mm,a.from_reference_mm,b.from_missing_mm,a.file,a.sha FROM failure a
        JOIN failure_audit b USING (file,brake,mode) JOIN sites s ON a.id=s.id;
        """)
        require(cx.execute('select count(*),count(distinct id),sum(withdrawn),sum(still_broken) from runs').fetchone()
                ==(480,60,480,14),'matrix')
        require(cx.execute('select count(*),sum(old_over),sum(new_over) from crossing join sites using(id,label)').fetchone()
                ==(120,9,0),'pairs')
        require(cx.execute('pragma integrity_check').fetchone()==('ok',),'integrity')
        cx.row_factory=sqlite3.Row
        def select(q):return [dict(r) for r in cx.execute(q)]
        maps=load(source/'地图.json')
        points={}
        for t in ('crossing','failure'):
            for v in select('SELECT * FROM '+t+' ORDER BY id,model'):
                key=Path('loss',v['brake']) if t=='failure' else Path('clean')
                k=key/relative(v['file'])
                require(records[k/'trace.npz']==v['sha'] and records[k/'review.json']==v['review'],'artifact')
                if t=='crossing':continue
                with np.load(source/k/'trace.npz') as z:
                    q=z['plant']
                    i=v['detected_ms']//20-1
                    xy=q[i:,:2]
                    step=np.linalg.norm(xy-xy[0],axis=1)*1000
                    require(abs(float(step.max())-v['extent_mm'])<1.e-7,'distance')
                    points[v['file']+v['brake']]=np.round(step,3).tolist()
        data=dict(maps=maps,pairs=select('SELECT * FROM crossing_audit ORDER BY id,model'),
                  runs=select('SELECT * FROM runs ORDER BY id,model,mode,brake'),points=points)
    cx.close()
    text=(HERE/'template.html').read_text().replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    with (out/'巡检60图.html').open('x') as fp:fp.write(text)
    print(len(maps),len(points),len(records),sha(db))

if __name__=='__main__':build(*map(Path,sys.argv[1:]))

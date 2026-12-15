"""Make an isolated SQLite catalog, leaving the real-robot database untouched."""
from pathlib import Path
from collections import Counter
import json,csv,sys,sqlite3
def read(path):
    return json.loads(path.read_text())
def index(root):
    out=root/'巡检索引.sqlite3'
    if out.exists():raise FileExistsError(out)
    db=sqlite3.connect(out)
    db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE environments(scene TEXT PRIMARY KEY,name TEXT,family TEXT,geometry TEXT,xml TEXT);
        CREATE TABLE runs(id TEXT PRIMARY KEY,scene TEXT REFERENCES environments,model TEXT,condition TEXT,
          met_expectation INTEGER,returned INTEGER,reason TEXT,seconds REAL,receipts INTEGER,plan INTEGER,
          position_m REAL,heading_deg REAL,trace TEXT);
        CREATE TABLE inspections(id TEXT REFERENCES runs,station INTEGER,seconds REAL,classification TEXT,path TEXT,
          PRIMARY KEY(id,station));
        CREATE VIEW review AS SELECT id,station,seconds,classification,path FROM inspections WHERE classification != 'normal';
    """)
    suite=root/'调度验证_v1'
    maps=[*sorted(suite.glob('P??/map.json')),*sorted((root/'新图复验').glob('P??/map.json'))]
    assert len(maps)==36
    for p in maps:
        s=read(p);sid=s['id']
        model=root/'全身验证'/(sid+'.xml')
        if p.parent.parent.name=='新图复验':model=p.parent/(sid+'.xml')
        assert model.exists()
        db.execute('INSERT INTO environments VALUES (?,?,?,?,?)',(sid,s['name'],s['family'],str(p.relative_to(root)),str(model.relative_to(root))))
    for role in ['reduced','v2','v3','v4','v5','v5-new']:
        folder=suite if role=='reduced' else root/('全身调度_'+role)
        if role=='v5-new':folder=root/'新图复验/v5'
        results=read(folder/'results.json')
        assert len(results)==(240 if role=='reduced' else 6 if role=='v5-new' else 30)
        for r in results:
            sid=r['id']
            rootdir=folder/sid if role=='reduced' else folder
            stem=r.get('job',sid)
            assert read(rootdir/(stem+'.json'))==r
            file=rootdir/(stem+'.json.gz')
            assert file.stat().st_size>1000
            rid=role+'-'+stem
            db.execute('INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (rid,sid,role,r.get('case','cross'),r['passed'],r['complete'],r['reason'],r['ms']/1000 if role=='reduced' else r['sim_s'],
                 r.get('accepted',r['receipts']),r.get('actions',r.get('count')),r.get('max_position'),r.get('max_angle'),str(file.relative_to(root))))
            for item in r.get('images',r.get('observations',[])):
                fp=rootdir/item['file'];assert fp.exists()
                db.execute('INSERT INTO inspections VALUES (?,?,?,?,?)',(rid,item['station'],item['ms']/1000,item.get('result',item.get('predicted')),str(fp.relative_to(root))))
    db.commit()
    assert not db.execute('PRAGMA foreign_key_check').fetchall()
    assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    with (root/'逐场巡检.csv').open('x',newline='',encoding='utf-8-sig') as f:
        rows=db.execute("SELECT scene,name,model,condition,met_expectation,returned,reason,seconds,receipts,plan,position_m,heading_deg,trace FROM runs JOIN environments USING(scene) ORDER BY scene,model DESC,condition")
        w=csv.writer(f);w.writerow(['场地','名称','模型版本','工况','符合预期','完整返回','结束原因','仿真时长秒','已接受回执','计划动作','最大回执位置误差m','最大回执朝向误差度','轨迹路径']);w.writerows(rows)
    for row in db.execute('SELECT model,count(*),sum(met_expectation),sum(returned),sum(receipts),sum(plan),max(position_m),max(heading_deg) FROM runs GROUP BY model'):print(row)
    print(db.execute('SELECT count(*) FROM inspections').fetchone())
    db.close()
if __name__=='__main__':index(Path(sys.argv[1]))

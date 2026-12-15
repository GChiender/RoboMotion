"""Append-only local recovery of the follow-up simulations. No network or robot adapters."""
import json,sys,sqlite3,shutil,tempfile
from contextlib import closing
from pathlib import Path
from s2r_settle.catalog import check,require,table,sha,relative
from .transfer_score import angles,read
from s2r_mission.branch import csv_out
ROOT=Path('视觉/接近串联01')
EXTRA=Path('备份/接近串联本地副本')
TABLES={'联合/接近对照.csv':'combo_approach','联合/接近选择.csv':'combo_choices',
        '迁移核验/迁移.csv':'combo_check','迁移核验/选择.csv':'combo_decisions','联合到位.csv':'combo_arrival'}

def safe_copy(f,d):
    require(f.is_file() and not f.is_symlink() and not d.is_symlink(),'input')
    d.parent.mkdir(exist_ok=True,parents=True)
    with f.open('rb') as a,d.open('xb') as b:shutil.copyfileobj(a,b,1024*1024)
    require(sha(f)==sha(d),'read back')

def collect(folder):
    result=[]
    for part in ('联合/接近对照.csv','迁移核验/迁移.csv'):
        rows=read(folder/part)
        require(len(rows)==(64 if part.startswith('联合') else 156),'inventory')
        for r in rows:
            path=relative(r['source']) if 'source' in r else Path('policy')/relative(r['path'])
            file=folder/path
            require(file.resolve().is_relative_to(folder.resolve()) and sha(file)==r['trace'],'input trace')
            for j,(ms,deg,mm,absolute) in enumerate(angles(file.parent)):
                result.append(dict(site=r['site'],model=r.get('model','sr9'),version=r['version'],sample=j,
                    read_ms=ms,spare_deg=deg,spare_mm=mm,abs_deg=absolute))
    csv_out(folder/'联合到位.csv',result)

def index(folder,db0,out):
    entries=check(folder)
    safe_copy(db0,out)
    with closing(sqlite3.connect(out)) as cx,cx:
        for f,h in sorted(entries.items()):
            rel=f.relative_to(folder)
            path=(ROOT/rel).as_posix()
            cx.execute('insert into files(path,groupset,bytes,sha256) values(?,?,?,?)',(path,'combo',f.stat().st_size,h))
            if rel.as_posix() in TABLES:
                name=TABLES[rel.as_posix()]
                n,meta=table(cx,f,name)
                cx.execute('insert into sources(path,table_name,rows,sha256) values(?,?,?,?)',(path,name,n,h))
                cx.executemany('insert into fields(table_name,field,origin) values(?,?,?)',[(name,k,v) for k,v in meta.items()])
        cx.execute("""create view combined_trials as
          select 'sr9' as model,a.site,a.version,a.strict,a.steps,a.tasks,a.signed,a.reason,a.end_ms,
          a.clearance_m,a.home_mm,a.trace,f.path from combo_approach a
          join files f on f.path='视觉/接近串联01/policy/'||a.path and f.sha256=a.trace
          union all
          select a.model,a.site,a.version,a.strict,a.steps,a.tasks,a.signed,a.reason,a.end_ms,
          a.clearance_m,a.home_mm,a.trace,f.path from combo_check a
          join files f on f.path='视觉/接近串联01/'||a.source and f.sha256=a.trace""")
        cx.execute('create unique index idx_combo on combo_check(site,model,version)')
        cx.execute('create unique index idx_comboa on combo_approach(site,version)')
        cx.execute('create unique index idx_comboc on combo_arrival(site,model,version,sample)')
        cx.execute('create view combined_review as select * from combined_trials where strict=0')
        require(cx.execute('select count(*) from combined_trials').fetchone()==(220,),'missing trace')
        require(cx.execute('pragma integrity_check').fetchall()==[('ok',)],'db consistency')
        return dict(data_rows=cx.execute('select sum(rows) from sources').fetchone()[0],
            tables=cx.execute("select count(*) from sqlite_schema where type='table'").fetchone()[0],
            views=cx.execute("select count(*) from sqlite_schema where type='view'").fetchone()[0],
            files=cx.execute('select count(*) from files').fetchone()[0],extra_objects=len(entries))

def recover(o,t):
    note=json.loads((t/'补充回读.json').read_text())
    key=note['manifest']
    require(len(key)==64 and all(x in '0123456789abcdef' for x in key),'key')
    path=o/EXTRA/key
    require(not path.is_symlink() and sha(path/'SHA256SUMS')==key and sha(t/'本轮.sqlite3')==note['base'],'manifest')
    with tempfile.TemporaryDirectory() as raw:
        work=Path(raw)
        dest=work/'copy'
        for p in check(path):
            safe_copy(p,dest/p.relative_to(path))
        safe_copy(path/'SHA256SUMS',dest/'SHA256SUMS')
        counts=index(dest,t/'本轮.sqlite3',work/'recovered.sqlite3')
        require(counts==note['index'] and sha(work/'recovered.sqlite3')==note['database']==sha(t/'巡检.sqlite3'),'restore')
        print('Offsite upload false. Local restore verified',counts,note['database'])

def stage(o,t):
    dst=o/ROOT
    dst.mkdir()
    for group in ('联合','迁移核验','policy','screen'):
        folder=t/group
        require(not folder.is_symlink() and folder.is_dir(),'group')
        for f in sorted(folder.rglob('*')):
            require(not f.is_symlink(),'link')
            if f.is_file():
                require(f.suffix in ('.npz','.csv','.json','.jsonl') or f.name in ('station1.png','station2.png','station3.png'),'unexpected artifact')
                safe_copy(f,dst/group/f.relative_to(folder))
    for name in ['policy.md','external.md','接近串联.md']:safe_copy(t/name,dst/name)
    collect(dst)
    with (dst/'SHA256SUMS').open('x') as out:
        for f in sorted(dst.rglob('*')):
            if f.is_file() and f.name!='SHA256SUMS':print(sha(f),f.relative_to(dst),sep='  ',file=out)
    key=sha(dst/'SHA256SUMS')
    folder=o/EXTRA/key
    folder.mkdir(parents=True)
    for f in check(dst):safe_copy(f,folder/f.relative_to(dst))
    safe_copy(dst/'SHA256SUMS',folder/'SHA256SUMS')
    counts=index(dst,t/'本轮.sqlite3',t/'巡检.sqlite3')
    with (t/'补充回读.json').open('x') as out:
        json.dump(dict(manifest=key,local_folder=str(folder),index=counts,
            base=sha(t/'本轮.sqlite3'),database=sha(t/'巡检.sqlite3'),remote_uploaded=False),out,ensure_ascii=False,indent=2)
    recover(o,t)

if __name__=='__main__':{'stage':stage,'restore':recover}[sys.argv[1]](*map(Path,sys.argv[2:]))

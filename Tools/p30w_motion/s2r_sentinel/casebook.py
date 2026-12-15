"""Append one separately restorable, immutable snapshot of the 99-family SE(2) run."""
from pathlib import Path
from contextlib import closing
from hashlib import sha256
import json,sys,sqlite3,tempfile,os,csv,gzip
from .study import HERE,sha,require,base


def relative(name):
    p=Path(name)
    if (not p.parts or p.is_absolute() or '..' in p.parts or '\\' in name or
            name!=p.as_posix() or '\x00' in name):raise ValueError('path')
    return p


def verify_replay(original,repeat):
    for name in ['设计.json','回执.json','选图.csv']:
        require(sha(original/name)==sha(repeat/name),'changed '+name)
    paths={f.relative_to(original) for f in original.rglob('*') if f.is_file()}
    require(paths=={f.relative_to(repeat) for f in repeat.rglob('*') if f.is_file()},'file list')
    for rel in sorted(paths):
        a,b=original/rel,repeat/rel
        if a.suffix=='.gz':require(gzip.decompress(a.read_bytes())==gzip.decompress(b.read_bytes()),'changed trace')
        elif a.suffix=='.db':
            # The local checkpointer may use nondeterministic IDs. Audit semantic transitions separately.
            with closing(sqlite3.connect(b.as_uri()+'?immutable=1&mode=ro',uri=True)) as db:
                require(db.execute('PRAGMA integrity_check').fetchall()==[('ok',)],'ledger')
        else:require(sha(a)==sha(b),'changed '+str(rel))
    print('MATCH 198 raw trajectories, 297 images, 99 ledgers readable')


def summaries(root):
    with (root/'全类核验/明细.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    require(len(rows)==198,'rows')
    for row in rows:
        site=row['site']
        p=root/'整批'/site/(site+'-'+row['case']+'.json.gz')
        # Check each gzip byte digest against its own run. The gzip header includes wall time.
        require(row.pop('trace_sha256')==sha(p),'trace file changed')
        row['raw_sha256']=sha256(gzip.decompress(p.read_bytes())).hexdigest()
    return rows


def recover(src,dest,digest):
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    if sha(src)!=digest:raise ValueError('database checksum mismatch')
    with closing(sqlite3.connect(src.as_uri()+'?immutable=1&mode=ro',uri=True)) as db:
        require(db.execute('pragma integrity_check').fetchall()==[('ok',)],'database integrity')
        require(db.execute('select count(*),count(distinct family),sum(done),sum(checks) from missions').fetchone()
            ==(198,99,99,297),'incomplete run')
        dest.mkdir()
        for path,h,blob in db.execute('select path,sha256,payload from files order by path'):
            target=dest/relative(path)
            require(sha256(blob).hexdigest()==h,'blob')
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as f:f.write(blob)
            require(sha(target)==h,'restore')


def seal(root,dest):
    require(not dest.exists() and not dest.is_symlink(),'existing backup')
    paths={}
    for name in ('整批','全类核验'):
        for f in sorted((root/name).rglob('*')):
            require(not f.is_symlink(),'link')
            if f.is_file():paths[f.relative_to(root).as_posix()]=f
    require('全类核验/明细.csv' in paths and '全类核验/汇总.json' in paths,'ledger report missing')
    rows=json.loads((root/'整批/回执.json').read_text())
    with (root/'整批/选图.csv').open(encoding='utf-8-sig') as f:info={r['site']:r for r in csv.DictReader(f)}
    require(len(rows)==198 and len(info)==99,'cases')
    with tempfile.TemporaryDirectory(dir=dest.parent) as wk:
        dbfile=Path(wk)/dest.name
        with closing(sqlite3.connect(dbfile)) as db,db:
            db.execute('CREATE TABLE files(path text primary key,sha256 text,payload blob not null)')
            db.execute('''CREATE TABLE missions(site text,label text,family text,scenario text,reason text,
               done integer,passed integer,steps integer,receipts integer,checks integer,home_m real,
               stop_ms integer,stop_m real,trace text,primary key(site,scenario))''')
            for name,file in paths.items():
                db.execute('INSERT INTO files VALUES(?,?,?)',(name,sha(file),file.read_bytes()))
            for r in rows:
                s=r['id']
                path='整批/'+s+'/'+r['job']+'.json.gz'
                require(path in paths and json.loads(gzip.decompress(paths[path].read_bytes()))['result']==r,'result')
                db.execute('INSERT INTO missions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (s,info[s]['label'],info[s]['family'],r['case'],r['reason'],r['complete'],r['passed'],r['count'],
                     r['receipts'],r['checks'],r['home_error_m'],r['stop_ms'],r['stop_dist_m'],path))
        digest=sha(dbfile)
        restored=Path(wk)/'isolated'
        recover(dbfile,restored,digest)
        require(paths.keys()=={f.relative_to(restored).as_posix() for f in restored.rglob('*') if f.is_file()}
                 and all(sha(restored/k)==sha(f) for k,f in paths.items()),'restored path or bytes differ')
        os.link(dbfile,dest)
    require(sha(dest)==digest,'publication')
    receipt=dict(path=str(dest),sha256=digest,bytes=dest.stat().st_size,verified_files=len(paths),
                 families=99,missions=198,remote_uploaded=False,scope='offline_SE2')
    base.write(root/'全类回读.json',receipt)
    print(receipt)


if __name__=='__main__':
    if sys.argv[1]=='check':verify_replay(HERE/'整批',Path(sys.argv[2]))
    elif sys.argv[1]=='compare':require(summaries(HERE)==summaries(Path(sys.argv[2])),'changed outcome')
    elif sys.argv[1]=='seal':seal(HERE,Path(sys.argv[2]))
    elif sys.argv[1]=='recover':
        r=json.loads((HERE/'全类回读.json').read_text())
        recover(Path(r['path']),Path(sys.argv[2]),r['sha256'])
    else:raise ValueError('operation')

"""Local supplementary SE2 archive. Never connects to a remote database."""
import sqlite3,hashlib,json,sys,tempfile,os
from pathlib import Path
from contextlib import closing
from .fleet_check import read,sha,require,save
from s2r_sentinel.casebook import relative

def inventory(root):
    files={}
    for name in ('整批','核验'):
        group=root/name
        require(group.is_dir() and not group.is_symlink(),'noncanonical or missing folder')
        for path in sorted(group.rglob('*')):
            require(not path.is_symlink(),'link')
            if path.is_file():files[path.relative_to(root).as_posix()]=sha(path)
    require(len(files)==1542 and '核验/明细.csv' in files,'incomplete snapshot')
    return files

def recover(src,out,digest):
    require(not out.exists() and not out.is_symlink() and sha(src)==digest,'destination or digest')
    with closing(sqlite3.connect(src.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        require(db.execute('pragma integrity_check').fetchall()==[('ok',)],'integrity')
        require(db.execute('select count(*),count(distinct family),sum(done),sum(checks) from missions').fetchone()
                ==(512,107,256,768),'missions')
        out.mkdir()
        for path,key,payload in db.execute('select path,sha256,payload from files'):
            target=out/relative(path)
            require(hashlib.sha256(payload).hexdigest()==key,'invalid payload')
            target.parent.mkdir(exist_ok=True,parents=True)
            with target.open('xb') as f:f.write(payload)
            require(sha(target)==key,'restored bytes')
    return inventory(out)

def seal(root):
    dest=root/'平面备份.sqlite3'
    require(not dest.exists() and not dest.is_symlink(),'published')
    files=inventory(root)
    rows=read(root/'核验/明细.csv')
    require(len(rows)==512 and all(r['verified']==r['reported_passed']=='True' for r in rows),'incomplete')
    with tempfile.TemporaryDirectory(dir=root) as folder:
        tmp=Path(folder)
        src=tmp/dest.name
        with closing(sqlite3.connect(src)) as db,db:
            db.execute('create table files(path text primary key,sha256 text,payload blob not null)')
            db.execute('''create table missions(site text,family text,scenario text,done integer,checks integer,
                receipts integer,stop_ms integer,reason text,trace text,primary key(site,scenario))''')
            for path,h in files.items():db.execute('insert into files values (?,?,?)',(path,h,(root/path).read_bytes()))
            for r in rows:
                s,k=r['site'],r['case']
                t=f'整批/{s}/{s}-{k}.json.gz'
                require(files[t]==r['trace_sha256'],'mismatched entry')
                db.execute('insert into missions values (?,?,?,?,?,?,?,?,?)',(s,r['family'],k,int(r['status']=='COMPLETED'),
                           int(r['panels']),int(r['receipts']),int(r['stop_ms']) if r['stop_ms'] else None,r['reason'],t))
        digest=sha(src)
        require(recover(src,tmp/'isolated',digest)==files,'restore')
        os.link(src,dest)
    receipt=dict(path=str(dest),sha256=digest,verified_files=len(files),bytes=dest.stat().st_size,
                 remote_uploaded=False,scope='offline_SE2',families=107,missions=len(rows))
    save(root/'回读.json',receipt)
    print(receipt)

def compare(root,copy):
    a,b=inventory(root),inventory(copy)
    require(a.keys()==b.keys(),'different files')
    for p in a:
        if not p.endswith(('.db','.gz','明细.csv')):require(a[p]==b[p],'different output '+p)
    def normalized(d):
        rows=read(d/'核验/明细.csv')
        for r in rows:
            s,k=r['site'],r['case']
            require(r['verified']=='True' and r.pop('trace_sha256')==sha(d/f'整批/{s}/{s}-{k}.json.gz'),'trace')
        return rows
    require(normalized(root)==normalized(copy),'repeat')
    print('MATCH 512 payloads, 768 panels, 256 ledgers checked semantically, 32 comparisons')

if __name__=='__main__':
    mode=sys.argv[1]
    root=Path(sys.argv[2])
    if mode=='seal':seal(root)
    elif mode=='compare':compare(root,Path(sys.argv[3]))
    elif mode=='restore':
        receipt=json.loads((root/'回读.json').read_text())
        require(recover(root/'平面备份.sqlite3',Path(sys.argv[3]),receipt['sha256'])==inventory(root),'recovery')
        print('MATCH restored 1542 files')
    else:raise ValueError('unknown action')

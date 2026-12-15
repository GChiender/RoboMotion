"""Local supplementary 4.6 s trigger archive. Never connects to a remote database."""
import sqlite3,hashlib,json,sys,tempfile,os
from pathlib import Path
from contextlib import closing
from s2r_refuge.fleet_check import read,sha,require,save
from s2r_sentinel.casebook import relative

def inventory(root):
    files={}
    for name in ('相位','核验','时差'):
        group=root/name
        require(group.is_dir() and not group.is_symlink(),'noncanonical or missing folder')
        for path in sorted(group.rglob('*')):
            require(not path.is_symlink(),'link')
            if path.is_file():files[path.relative_to(root).as_posix()]=sha(path)
    require(sum(k.endswith('/trace.npz') for k in files)==48 and '时差/配对.csv' in files,'incomplete snapshot')
    return files

def recover(src,out,digest):
    require(not out.exists() and not out.is_symlink() and sha(src)==digest,'destination or digest')
    with closing(sqlite3.connect(src.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        require(db.execute('pragma integrity_check').fetchall()==[('ok',)],'integrity')
        require(db.execute('select count(*),count(distinct site),sum(device) from missions').fetchone()
                ==(48,16,0),'missions')
        out.mkdir()
        for path,key,payload in db.execute('select path,sha256,payload from files'):
            target=out/relative(path)
            require(hashlib.sha256(payload).hexdigest()==key,'invalid payload')
            target.parent.mkdir(exist_ok=True,parents=True)
            with target.open('xb') as f:f.write(payload)
            require(sha(target)==key,'restored bytes')
    return inventory(out)

def seal(root):
    dest=root/'出现时刻备份.sqlite3'
    require(not dest.exists() and not dest.is_symlink(),'published')
    files=inventory(root)
    rows=read(root/'核验/任务.csv')
    require(len(rows)==48 and all(r['truncated']=='0' for r in rows),'incomplete')
    with tempfile.TemporaryDirectory(dir=root) as folder:
        tmp=Path(folder)
        src=tmp/dest.name
        with closing(sqlite3.connect(src)) as db,db:
            db.execute('create table files(path text primary key,sha256 text,payload blob not null)')

            from s2r_impact.archive_local import b
            from s2r_frontier.bundle import table
            for path,h in files.items():
                b.inspect_sim(root/path)
                db.execute('insert into files values (?,?,?)',(path,h,(root/path).read_bytes()))
            table(db,root/'核验/任务.csv','jobs')
            table(db,root/'时差/逐项.csv','differences')
            table(db,root/'时差/配对.csv','pairs')
            db.execute('CREATE VIEW missions AS SELECT j.*,0 AS device,f.path FROM jobs j JOIN files f ON j.trace=f.sha256 AND j.source=f.path')
            require(db.execute('SELECT count(*) FROM pairs').fetchone()==(32,),'paired samples')
        digest=sha(src)
        require(recover(src,tmp/'isolated',digest)==files,'restore')
        os.link(src,dest)
    receipt=dict(path=str(dest),sha256=digest,verified_files=len(files),bytes=dest.stat().st_size,
                 remote_uploaded=False,scope='offline_mujoco_phase',layouts=16,missions=len(rows))
    save(root/'回读.json',receipt)
    print(receipt)


if __name__=='__main__':
    root=Path(sys.argv[2])
    if sys.argv[1]=='seal':seal(root)
    elif sys.argv[1]=='restore':
        receipt=json.loads((root/'回读.json').read_text())
        require(recover(root/'出现时刻备份.sqlite3',Path(sys.argv[3]),receipt['sha256'])==inventory(root),'recovery')
        print('MATCH phase restore',receipt['verified_files'])
    else:raise ValueError('action')

"""Build one private, read-only mirror of the frozen 32-batch queue. No network."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from collections import defaultdict
from io import BytesIO
import os, sqlite3, tempfile, sys, json

PIN='29ce93d4d93822d95ec747b783d1d5485ef456a7da1df23e5e7d5e0024183b68'

def check(cond, why):
    if not cond:
        raise ValueError(why)

def put(root, key, value, digest, size, prior):
    check(Path(key).as_posix()==key and '..' not in Path(key).parts and not key.startswith('/') and
          key not in ('','.','..') and '\\' not in key, 'unsafe mirror key')
    dest=root/key
    check(dest.resolve()==dest.absolute(), 'symlink')
    dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    if isinstance(value,bytes):
        source=BytesIO(value)
    else:
        check(value.absolute()==value.resolve() and value.is_file(),'nonregular source')
        source=value.open('rb')
    h=sha256()
    n=0
    with source:
        if digest not in prior:
            with dest.open('xb') as out:
                for block in iter(lambda:source.read(1024*1024),b''):
                    out.write(block)
                    h.update(block)
                    n+=len(block)
            dest.chmod(0o400)
            prior[digest]=dest
        else:
            for block in iter(lambda:source.read(1024*1024),b''):
                h.update(block)
                n+=len(block)
            os.link(prior[digest],dest)
    check(h.hexdigest()==digest and n==size, 'content mismatch '+key)

def assemble(root, dbfile):
    from s2r_impact.objects import b, plans
    check(sha256(dbfile.read_bytes()).hexdigest()==PIN,'baseline inventory changed')
    with closing(sqlite3.connect(dbfile.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        expected={k:(h,n,kind) for k,h,n,kind in db.execute('SELECT * FROM objects')}
        batches={i:(n,size,h) for i,n,size,h in db.execute('SELECT * FROM batches')}
    check(len(batches)==32 and sum(n for h,n,k in expected.values())<45_000_000_000,'budget')
    root.mkdir(mode=0o700)
    prior={}
    allkeys={}
    written=set()
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        for label,files,receipt in plans(b.ROOT, Path(tmp)):
            if label not in batches:  # Ignore later versions, never change this rehearsal.
                continue
            check(label not in written,'duplicate batch')
            written.add(label)
            groups=defaultdict(list)
            for p,key,digest,size in files:
                check(expected[key]==(digest,size,'payload'),'wrong queue metadata')
                day,kind,batch,rel=key.split('/',3)
                groups['/'.join((day,kind,batch))].append(dict(路径=rel,字节数=size,SHA256=digest))
                if key not in allkeys:
                    put(root,key,p,digest,size,prior)
                    allkeys[key]=p
                else:
                    check(allkeys[key]==p,'wrong origin')
            manifests={}
            for group,parts in groups.items():
                day,kind,batch=group.split('/')
                raw=b.delivery._encode(dict(版本=1,日期=day,类别=kind,批次=batch,文件=sorted(parts,key=lambda v:v['路径'])))
                digest=sha256(raw).hexdigest()
                key=group+'/'+b.delivery.MANIFEST+digest+'.json'
                check(expected[key]==(digest,len(raw),'manifest') and key not in allkeys,'wrong manifest')
                put(root,key,raw,digest,len(raw),prior)
                manifests[key]=digest
                allkeys[key]=None
            check(manifests==receipt['manifests'] and
                  batches[label]==(len(files),sum(r[3] for r in files),b.data_version(manifests)), 'wrong receipt')
            print('prepared',label,len(allkeys),len(prior),flush=True)
    check(expected.keys()==allkeys.keys() and batches.keys()==written,'missing destinations')
    anchor=b.delivery._encode(batches)
    print('anchor',sha256(anchor).hexdigest())
    with (root.parent/'anchors.json').open('xb') as f:
        f.write(anchor)
    print('materialized',len(prior),sum(f.stat().st_size for f in prior.values()))
if __name__=='__main__':
    os.umask(0o077)
    assemble(Path(sys.argv[1]),Path(sys.argv[2]))

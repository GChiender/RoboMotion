"""Read-only inventory across append-only snapshots. Never an upload plan."""
from collections import defaultdict
from pathlib import Path
from contextlib import closing
from hashlib import sha256
from unicodedata import normalize
import re,json,sqlite3,tempfile,sys
from .archive_local import b
from s2r_frontier.bundle import require,safe_copy
import patrol_queue as queue

class Registry:
    def __init__(self):
        self.objects={}
        self.directories={}
        self.seen=defaultdict(set)
    def put(self,group,key,digest,size):
        if not re.fullmatch('[a-f0-9]{64}',digest) or type(size)!=int or size<0:raise ValueError('invalid object')
        parts=key.split('/')
        if any(not x or x in ('.','..') or x!=x.strip() or '\\' in x for x in parts):
            raise ValueError('noncanonical destination')
        name=normalize('NFC',key).casefold()
        if name in self.seen[group] or name in self.directories:raise ValueError('duplicate or folder')
        record=(key,digest,size)
        existing=self.objects.get(name)
        if existing is not None and existing!=record:raise ValueError('conflict across batches')
        for index in range(1,len(parts)):
            sub='/'.join(parts[:index])
            lower=normalize('NFC',sub).casefold()
            if lower in self.objects or self.directories.setdefault(lower,sub)!=sub:
                raise ValueError('conflicting parent')
        self.seen[group].add(name)
        self.objects[name]=record
        return existing is None

def plans(backup,temp):
    for d in [backup,*sorted((backup/'仿真增量').iterdir())]:
        receipt=json.loads(b.ar.regular(d/'本地只增回读.json').read_text())
        plan=b.ar.regular(d/'待传清单.json')
        require(receipt['expected_plan_sha256']==b.ar.checksum(plan),'plan changed')
        meta=json.loads(plan.read_text())
        require(meta['count']==len(meta['entries']) and meta['destination']==b.NASROOT==b.nas.ROOT
            and meta['capture_id']==b.CAP and meta['run_id']==b.RUN,'destination')
        pairs={r['relative_to_authorized_root']:(r['sha256'],r['bytes']) for r in meta['entries']}
        require(len(pairs)==meta['count'],'duplicate destination')
        if d==backup:
            queue.pin(d/'本地只增回读.json',queue.LEGACY_RAW)
            # Use the archived bytes. Generating this NPZ with a different numpy
            # version can change the ZIP payload. check-all runs in the store venv.
            files=[]
            for key in pairs:
                _,_,_,section,relative=key.split('/',4)
                require(b.route(relative,section)==key,'snapshot reference')
                root={'原始':b.RAW,'整理':b.A,'索引':b.ROOT}[section]
                files.append((b.ar.regular(root/relative),key))
        else:
            src=b.ar.regular(d/'仿真索引.json')
            source=json.loads(src.read_text())
            require(b.data_version(source)==d.name and source['run_id']==b.RUN and source['capture_id']==b.CAP,'index')
            local={}
            for obj in source['files']:
                key=b.sim_key(obj['source'],obj['sha256'])
                require(key==obj['destination'] and pairs[key]==(obj['sha256'],obj['bytes']),'wrong object')
                local[key]=b.frozen(key)
            files=[(p,k) for k,p in sorted(local.items())]+[(src,b.route('索引/'+d.name+'/仿真索引.json','仿真'))]
        require(len(files)==len(pairs) and {k for _,k in files}==pairs.keys(),'inventory')
        yield d.name,[(p,k,*pairs[k]) for p,k in files],receipt
    for d,files,receipt in (queue.patrol_rows(),queue.age_rows(temp)):
        yield d.name,[(p,k,b.ar.checksum(p),p.stat().st_size) for p,k in files],receipt

def inventory(base,out):
    reg=Registry()
    versions={}
    seen=set()
    with tempfile.TemporaryDirectory(dir=out.parent) as f:
        folder=Path(f);db=folder/'inventory.sqlite3'
        with closing(sqlite3.connect(db)) as cx,cx:
            cx.executescript("""
             CREATE TABLE batches(id TEXT PRIMARY KEY,files INTEGER,bytes INTEGER,manifest_sha TEXT);
             CREATE TABLE objects(path TEXT PRIMARY KEY,sha256 TEXT,bytes INTEGER,kind TEXT);
             CREATE TABLE used(batch TEXT,path TEXT, PRIMARY KEY(batch,path));
             CREATE INDEX used_key ON used(path);
             CREATE VIEW copies AS SELECT o.*,count(*) AS uses FROM objects o JOIN used USING(path) GROUP BY o.path;
             CREATE VIEW by_batch AS SELECT b.id AS batch,b.files,b.bytes,o.kind,count(*) AS refs,
               sum(o.bytes) AS payload FROM batches b JOIN used u ON b.id=u.batch JOIN objects o USING(path)
               GROUP BY b.id,o.kind;
            """)
            for label,files,receipt in plans(base,folder):
                groups=defaultdict(list);total=0
                require(receipt['state']=='offline_rehearsal_verified' and receipt['remote_uploaded'] is False,'receipt')
                def put(key,digest,size,kind):
                    if reg.put(label,key,digest,size):
                        cx.execute('INSERT INTO objects VALUES(?,?,?,?)',(key,digest,size,kind))
                    cx.execute('INSERT INTO used VALUES(?,?)',(label,key))
                for p,key,digest,size in files:
                    group=b.delivery._group(key)
                    require(b.nas.path_for(key)==b.NASROOT+'/'+key,'location')
                    if p not in seen:
                        v=b.delivery._version(p)
                        require(v[2]==size and b.ar.checksum(p)==digest,'content')
                        seen.add(p)
                        versions[p]=(v,digest)
                    version,prior=versions[p]
                    require(prior==digest and version[2]==size,'source reused under a different hash')
                    put(key,digest,size,'payload')
                    groups[group].append(dict(路径=key[len(group)+1:],字节数=size,SHA256=digest))
                    total+=size
                manifests={}
                for group,parts in groups.items():
                    day,kind,name=group.split('/')
                    raw=b.delivery._encode(dict(版本=1,日期=day,类别=kind,批次=name,文件=sorted(parts,key=lambda v:v['路径'])))
                    digest=sha256(raw).hexdigest()
                    key=group+'/'+b.delivery.MANIFEST+digest+'.json'
                    put(key,digest,len(raw),'manifest')
                    manifests[key]=digest
                require(total==receipt['total_bytes'] and len(files)==receipt.get('files_with_index',receipt.get('file_count'))
                        and manifests==receipt['manifests'] and b.data_version(manifests)==receipt['manifest_sha256'],'canonical')
                cx.execute('INSERT INTO batches VALUES(?,?,?,?)',(label,len(files),total,receipt['manifest_sha256']))
                print(label,len(files),total,len(seen),flush=True)
            queue.unchanged({p:v for p,(v,_) in versions.items()})
            require(cx.execute('pragma integrity_check').fetchall()==[('ok',)],'integrity')
            require(cx.execute("select count(*) from by_batch where kind='payload' and (files!=refs or bytes!=payload)").fetchone()==(0,),'refs')
            totals=dict(batches=cx.execute('select count(*) from batches').fetchone()[0],
                        distinct_local_sources=len(versions),remote_uploaded=False,scope='local inventory')
            for kind in ('manifest','payload'):
                n,refs,size,logical=cx.execute('select count(*),sum(uses),sum(bytes),sum(uses*bytes) from copies where kind=?',(kind,)).fetchone()
                totals[kind]=dict(unique=n,references=refs,bytes=size,logical_bytes=logical)
        safe_copy(db,out)
        totals.update(sha256=b.ar.checksum(out))
    return totals

if __name__=='__main__':
    target=Path(sys.argv[1])
    require(not target.exists() and not target.is_symlink(),'new destination required')
    result=inventory(b.ROOT,target)
    with target.with_suffix('.json').open('x') as fh: print(json.dumps(result,indent=2),file=fh)
    print(result)

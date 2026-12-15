"""Offline P30W 32-batch recovery. Only the target mirror and pinned anchors are inputs."""
from pathlib import Path
import os,json,re,sys,csv,hashlib,stat
from collections import defaultdict
from unicodedata import normalize

ANCHOR='b6acf2488d6c0a2c8d326d6681003fefca42440e8f12e52c51b3af8c7598b594'
RUN='p30w-turn-20261212t100859z'
CAP='53db074df5474674804aa45eaf3fbfb1'

def check(cond,why):
    if not cond:
        raise ValueError(why)

def hashed(p):
    with p.open('rb') as f:
        if not hasattr(hashlib,"file_digest"):
            h=hashlib.sha256()
            for chunk in iter(lambda:f.read(1048576),b""):
                h.update(chunk)
            return h.hexdigest()
        return hashlib.file_digest(f,'sha256').hexdigest()

def digest(obj):
    return hashlib.sha256((json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()).hexdigest()

def path_key(key):
    check(isinstance(key,str) and key and not any(ord(c)<32 or c in '\\:' for c in key)
          and all(part and part not in ('.','..') and part==part.strip() for part in key.split('/')),
          'unsafe relative path')
    return key

def regular_files(root):
    check(root.absolute()==root.resolve() and root.is_dir(), 'invalid root')
    files={}
    def fail(exc):
        raise exc
    for folder,dirs,names in os.walk(root,onerror=fail):
        base=Path(folder)
        for name in dirs:
            check(not (base/name).is_symlink(),'symlink')
        for name in names:
            p=base/name
            attr=p.lstat()
            check(stat.S_ISREG(attr.st_mode) and not (attr.st_mode & 0o222),'nonregular or mutable file')
            files[path_key(p.relative_to(root).as_posix())]=p
    return files

def check_blob(path,sha,n):
    check(path.stat().st_size==n and hashed(path)==sha,'mismatch '+path.name)

def anchors(path):
    check(path.resolve()==path.absolute() and hashed(path)==ANCHOR,'wrong anchor')
    return json.loads(path.read_text())

def manifest(keys, trusted):
    groups=defaultdict(dict)
    batches=defaultdict(dict)
    accepted={}
    listed={}
    for key,file in keys.items():
        if len(key.split('/'))!=4:
            continue
        parts=key.split('/')
        h=hashed(file)
        check(parts[3]=='归档清单-'+h+'.json','unknown or altered manifest')
        meta=json.loads(file.read_text())
        check([meta['日期'],meta['类别'],meta['批次']]==parts[:3] and meta['版本']==1,'wrong group')
        payload=meta['文件']
        label='归档_'+parts[2]
        if parts[2]==RUN:
            versions=[r['路径'].split('/')[2] for r in payload if r['路径'].startswith('仿真/索引/')]
            check(len(versions)<=1,'multiple versions')
            label=versions[0] if versions else '备份'
        check(label in trusted,'untrusted batch')
        groups[label][key]=h
        for row in payload:
            k='/'.join(parts[:3])+'/'+path_key(row['路径'])
            info=(row['SHA256'],row['字节数'])
            check(k in keys and k not in batches[label] and listed.setdefault(k,info)==info,
                  'missing, duplicate or conflicting payload '+k)
            batches[label][k]=info
        accepted[key]=file
    check(groups.keys()==trusted.keys() and set(accepted).isdisjoint(listed)
          and set(accepted)|set(listed)==set(keys),'incomplete or unexpected mirror')
    for batch,sub in batches.items():
        check(trusted[batch]==[len(sub),sum(size for sha,size in sub.values()),digest(groups[batch])],
              'untrusted contents '+batch)
    return batches,listed

def verify(root, anchor):
    trusted=anchors(anchor)
    keys=regular_files(root)
    batches,listed=manifest(keys,trusted)
    for i,(k,(sha,n)) in enumerate(sorted(listed.items()),1):
        check_blob(keys[k],sha,n)
        if i%5000==0:
            print('verified',i,flush=True)
    return batches

def emit(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def expand(root, out, batches):
    out.mkdir(mode=0o700)
    stats=[]
    mappings=defaultdict(dict)
    dirs=set()
    for label,files in sorted(batches.items()):
        rels={}
        database=[]
        exclude=set()
        if re.fullmatch('[0-9a-f]{64}',label):
            kind='simulation'
            k,=[k for k in files if k.endswith('/仿真索引.json')]
            exclude.add(k)
            idx=json.loads((root/k).read_text())
            check(idx['run_id']==RUN and idx['capture_id']==CAP and digest(idx)==label,'version mismatch')
            for record in idx['files']:
                dest=record['destination']
                src=path_key(record['source'])
                check(src not in rels and files[dest]==(record['sha256'],record['bytes']),'index mismatch')
                rels[src]=dest
                mappings[src][label]=record['sha256']
        elif label=='备份':
            kind='recording'
            for key in files:
                src=path_key(key.split('/',3)[3])
                check(src not in rels,'repeated origin')
                rels[src]=key
        elif label=='归档_巡检30_20261212_01':
            kind='patrol'
            k,=[k for k in files if k.endswith('/可移植清单.json')]
            index=json.loads((root/k).read_text())
            exclude.add(k)
            for row in index['objects']:
                src=path_key(row['source'])
                dest=row['object']
                check(src not in rels and files[dest]==(row['object_sha256'],row['object_bytes']),'patrol index')
                if src.endswith(('.sqlite3','.db')):
                    database.append(row)
                    exclude.add(dest)
                else:
                    check(files[dest]==(row['sha256'],row['bytes']),'patrol mismatch')
                    rels[src]=dest
        else:
            check(label=='归档_采样时差_巡检36_01','unknown group')
            kind='patrol_age'
            k,=[k for k in files if k.endswith('/SHA256SUMS.txt')]
            exclude.add(k)
            for line in (root/k).read_text().splitlines():
                h,src=line.split('  ',1)
                src=path_key(src)
                dest,=[d for d in files if d.split('/',4)[4]==src.replace('.json.gz','.jsonl.gz')]
                check(src not in rels and files[dest][0]==h,'age mismatch')
                rels[src]=dest
        check(set(rels.values())|exclude==files.keys(),'unexpected destination')
        base=out/label
        for src,dest in rels.items():
            target=base/src
            if target.parent not in dirs:
                target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
                dirs.add(target.parent)
            os.link(root/dest,target)
            check((root/dest).samefile(target),'wrong relative link')
        if database:
            from s2r_blind.cold_record import sqlite
            sqlite(root,base,database)
        stats.append(dict(batch=label,kind=kind,payload=len(files),payload_bytes=sum(n for h,n in files.values()),
                          restored_files=len(rels)+len(database),logical_sqlite=len(database),
                          exact_bytes=len(rels),archive_only=len(exclude)-len(database)))
        print('expanded',label,len(rels),len(database),flush=True)
    versions=sum(len(v) for v in mappings.values())
    aliases=sum(len(set(v.values()))>1 for v in mappings.values())
    emit(out/'批次.csv',stats)
    return dict(sim_versions=sum(s['kind']=='simulation' for s in stats),sim_paths=versions,
                sim_names=len(mappings),sim_names_with_different_bytes=aliases,
                batches=len(stats),expanded=sum(s['restored_files'] for s in stats),
                exact_byte_paths=sum(s['exact_bytes'] for s in stats),
                logical_sqlite=sum(s['logical_sqlite'] for s in stats))

if __name__=='__main__':
    os.umask(0o077)
    root,out=map(Path,sys.argv[1:])
    check(out.absolute()==out.resolve() and not out.exists() and not out.resolve().is_relative_to(root.resolve()),'new target required')
    batches=verify(root/'objects',root/'anchors.json')
    info=expand(root/'objects',out,batches)
    print('restored',info,flush=True)
    with (out/'回读.json').open('x') as f:
        print(json.dumps(info,indent=2),file=f)

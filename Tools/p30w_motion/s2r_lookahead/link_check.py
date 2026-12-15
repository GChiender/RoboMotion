"""Portable U mission evidence. Only local, offline validation."""
import base64
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys
import tempfile
import zlib
from s2r_refuge.fleet_check import write
from .link import q,CASES,design


def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def permitted(job):
    return [job+'.json',job+'.db']+[f'{job}-{i}.png' for i in (1,2,3)]


def archive(args):
    root,dest,receipt=args
    job=receipt['job']
    src=root/job
    path=dest/'轨迹'/(job+'.jsonl')
    with path.open('x') as f:
        for name in permitted(job):
            trace=name.endswith('.json')
            source=src/(name+'.gz' if trace else name)
            if not source.exists():
                continue
            q.need(not source.is_symlink(),'unexpected link')
            raw=gzip.decompress(source.read_bytes()) if trace else source.read_bytes()
            if trace:
                q.need(receipt['error'] or q.digest(raw)==receipt['raw_sha256'],'receipt')
            row=dict(name=name,sha256=q.digest(raw),data=base64.b64encode(gzip.compress(raw,compresslevel=2,mtime=0)).decode())
            print(json.dumps(row,separators=(',',':')),file=f)
    return dict(receipt,bundle_sha256=q.sha(path))


def unpack(folder,job,rows):
    allow=set(permitted(job))
    for row in rows:
        name=row['name']
        q.need(name in allow,'attachment name')
        allow.remove(name)
        decoder=zlib.decompressobj(31)
        try:
            raw=decoder.decompress(base64.b64decode(row['data'],validate=True),16*1024**2)
        except zlib.error as exc:
            raise ValueError('damaged gzip') from exc
        q.need(decoder.eof and not decoder.unused_data and decoder.unconsumed_tail==b'' and
               q.digest(raw)==row['sha256'],'attachment digest')
        with (folder/name).open('xb') as f:
            f.write(raw)
    q.need(job+'.json' not in allow and job+'.db' not in allow,'missing record')


def pack(src,dest):
    cfg=design()
    q.need(json.loads((src/'设计.json').read_bytes())==cfg,'input drift')
    receipts=json.loads((src/'回执.json').read_bytes())
    q.need([r['job'] for r in receipts]==['-'.join(j) for j in cfg['jobs']],'unexpected jobs')
    dest.mkdir()
    (dest/'轨迹').mkdir()
    with ProcessPoolExecutor(5) as pool:
        bundles=list(pool.map(archive,[(src,dest,r) for r in receipts]))
    save(dest/'设计.json',dict(cfg,bundles=bundles))


def per_site(args):
    from . import link_audit as audit
    src,scene,legs,control_hash,specs=args
    site=scene['id']
    records=[]
    ref=None
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        folder=root/site
        folder.mkdir()
        for case,meta in zip(CASES,specs,strict=True):
            job=site+'-'+case
            source='轨迹/'+job+'.jsonl'
            row=dict(site=site,family=scene['family'],case=case,verified=False,error='',device=0,authorized=0,
                     source=source,raw_sha256=meta['raw_sha256'])
            details={}
            photos=[]
            path=src/source
            q.need(job==meta['job'] and meta['bundle_sha256']==q.sha(path),'archive identity')
            try:
                q.need(not meta['error'],meta['error'])
                with path.open() as f:
                    unpack(folder,job,map(json.loads,f))
                raw=(folder/(job+'.json')).read_bytes()
                q.need(q.digest(raw)==meta['raw_sha256'],'trace digest')
                data=json.loads(raw)
                stats,details,photos=audit.check(root,scene,legs,case,data,ref,control_hash)
                row.update(stats)
                row['verified']=True
                if case=='nominal':
                    ref=data
            except Exception as exc:
                row['error']=f'{type(exc).__name__}: {exc}'
            fault=dict(site=site,case=case,verified=row['verified'],error=row['error'],**details) if case!='nominal' else None
            records.append((row,fault,photos))
    return records


def audit(src,dest):
    from .link_report import report
    cfg=json.loads((src/'设计.json').read_bytes())
    bundles=cfg.pop('bundles')
    q.need(cfg==design() and len(bundles)==len(cfg['jobs']),'plan drift')
    args=[(src,cfg['maps'][s],cfg['routes'][s],cfg['nominal_hash'][s],bundles[i:i+4])
          for s,i in zip(q.SITES,range(0,len(bundles),4),strict=True)]
    with ProcessPoolExecutor(5) as pool:
        results=[item for group in pool.map(per_site,args) for item in group]
    rows=[r for r,_,_ in results]
    faults=[f for _,f,_ in results if f]
    images=[p for _,_,photos in results for p in photos]
    write(dest/'明细.csv',rows)
    write(dest/'失联.csv',faults)
    if images:
        write(dest/'点检.csv',images)
    else:
        (dest/'点检.csv').write_text('site,case,station\n')
    summary,text=report(rows,faults,images)
    save(dest/'汇总.json',summary)
    (dest/'复盘.md').write_text(text)
    print(summary,flush=True)


def verify(src):
    src=Path(src)
    expected={src/n for n in ('明细.csv','失联.csv','点检.csv','设计.json','汇总.json','复盘.md','轨迹')}
    expected.update(src/'轨迹'/(s+'-'+c+'.jsonl') for s in q.SITES for c in CASES)
    q.need(not src.is_symlink() and set(src.rglob('*'))==expected and
           all(not p.is_symlink() and (p.is_dir() if p.name=='轨迹' else p.is_file())
               for p in expected),'unexpected inventory')
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)
        audit(src,dest)
        for p in dest.iterdir():
            q.need((src/p.name).read_bytes()==p.read_bytes(),p.name)


def score(src):
    audit(src,src)


if __name__=='__main__':
    dict(pack=pack,score=score,verify=verify)[sys.argv[1]](*map(Path,sys.argv[2:]))

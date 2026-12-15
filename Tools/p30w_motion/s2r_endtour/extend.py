"""Offline rehearsal for the previously uncovered closed recordings. Never constructs a DSM client."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,os,sys,hashlib
from collections import defaultdict
from .source import HERE,sha,require
from . import vault
from s2r_impact.archive_local import b
from s2r_sameworld.audit import load,output
ROOT='/offline/p30w'
CLOSED={'telemetry','video0','video2','video0_time','video2_time'}

def destination(s,key):
    if s not in ('A','B','C','E','F','G') or not vault.allowed(s,key) or vault.kind(key) not in CLOSED:
        raise ValueError('unexpected source')
    batch=vault.SESS[s].split('_',1)[1]
    day=batch[:4]+'-'+batch[4:6]+'-'+batch[6:8]
    kind='图像' if key.startswith('同步影像/') else '运控'
    if s=='C':
        # Derive an independent, resumable batch for each stream and every 64 closed files.
        lane={'raw':'main','独立遥测链路':'link','定向遥测':'pilot','定向遥测实录':'direct','同步影像':'video'}[key.split('/')[0]]
        part=int(Path(key).name.split('.')[0])//64
        batch+=f'_{lane}_{part:03d}'
    name=f'{day}/{kind}/P30W-C0-HW0D3_{s}_{batch}/{key}'
    b.delivery._group(name)
    require(b.nas.ROOT==b.NASROOT==ROOT and b.nas.path_for(name)==ROOT+'/'+name,'wrong target')
    return name

def inputs():
    anchor=load(HERE/'本地原始锚点.json')
    index=vault.ROOT/'manifest.json'
    require(vault.digest(index)==anchor['sha256']=='0dbcb5df39236ce39991cb899ccb3718cf1768a51fcc9e6dc35e6fafbaeabe77','unknown snapshot')
    rows=load(index);vault.layout(rows)
    chosen=[]
    for row in rows:
        sid,rel=row['sid'],row['rel']
        if sid=='D' or row['category'] not in CLOSED:continue
        path=vault.SRC/vault.SESS[sid]/rel
        require(path.is_file() and path.resolve()==path and b.delivery._version(path)[2]==row['bytes'],'changed source')
        chosen.append((path,destination(sid,rel),row))
    require(len(chosen)==len(set(k.casefold() for _,k,_ in chosen))==4208 and
        sum(r['bytes'] for _,_,r in chosen)==42458953716,'wrong group')
    return chosen

def records():return [(f,k) for f,k,r in inputs()]

def reference(items):
    data=defaultdict(list)
    for f,k,r in items:
        group=b.delivery._group(k)
        data[group].append(dict(路径=k[len(group)+1:],字节数=r['bytes'],SHA256=r['sha256']))
    parts={}
    for group,entries in sorted(data.items()):
        day,kind,batch=group.split('/')
        x=dict(版本=1,日期=day,类别=kind,批次=batch,文件=sorted(entries,key=lambda v:v['路径']))
        digest=hashlib.sha256(b.delivery._encode(x)).hexdigest()
        parts[group+'/'+b.delivery.MANIFEST+digest+'.json']=digest
    return parts

def verify(receipt,items):
    groups=reference(items)
    require(receipt['state']=='verified' and not receipt['source_deleted'] and
        receipt['file_count']==len(items) and receipt['total_bytes']==sum(x['bytes'] for _,_,x in items)
        and receipt['manifests']==groups and receipt['manifest_count']==len(groups) and
        receipt['manifest_sha256']==b.data_version(groups),'manifest changed')

def local_batch(group):
    vault.private()
    with TemporaryDirectory(dir=vault.STORE,prefix='rehearsal_') as folder:
        test=b.Trial(Path(folder)/'private')
        receipt=b.delivery.deliver(test,[(p,k) for p,k,_ in group],Path(folder)/'proof',progress=lambda *args:None)
        verify(receipt,group)
        require(receipt['uploaded']==len(group) and not receipt['reused'] and receipt['manifest_count']==1,'group counts')
        return receipt['manifests'],len(group),receipt['total_bytes']

def batches(rows):
    groups=defaultdict(list)
    for r in rows:groups[b.delivery._group(r[1])].append(r)
    return sorted(groups.values(),key=lambda g:(g[0][2]['category']!='telemetry',-sum(r['bytes'] for _,_,r in g)))

def rehearsal(dest):
    require(dest.is_absolute() and dest.resolve()==dest and not dest.is_symlink() and not dest.exists(),'fresh output')
    rows=inputs()
    vault.private()
    from concurrent.futures import ProcessPoolExecutor,as_completed
    manifest={};count=size=0
    with ProcessPoolExecutor(7) as workers:
        pending=[workers.submit(local_batch,part) for part in batches(rows)]
        for job in as_completed(pending):
            group,n,bytes_=job.result()
            require(not set(group)&set(manifest),'conflicting manifests')
            manifest.update(group);count+=n;size+=bytes_
            print('read back',len(manifest),len(pending),count,size,flush=True)
    result=dict(manifests=manifest,manifest_count=len(manifest),file_count=count,total_bytes=size,
            manifest_sha256=b.data_version(manifest),state='verified',source_deleted=False)
    verify(result,rows)
    dest.mkdir(mode=0o700)
    note={k:result[k] for k in ('file_count','total_bytes','manifest_count','manifests','manifest_sha256')}
    note.update(remote_uploaded=False,state='offline_rehearsal_verified',local_only=True,
                excluded='D covered by older manifest. One partial and 14 ancillary files kept only in the local snapshot.')
    with (dest/'演练.json').open('x') as f:json.dump(note,f,ensure_ascii=False,indent=2)
    output(dest/'待传.csv',[dict(id=r['id'],sid=r['sid'],destination=k,bytes=r['bytes'],sha256=r['sha256']) for _,k,r in rows])
    print('local only',note['manifest_count'],note['manifest_sha256'])
if __name__=='__main__':
    os.umask(0o077)
    rehearsal(Path(sys.argv[1]))

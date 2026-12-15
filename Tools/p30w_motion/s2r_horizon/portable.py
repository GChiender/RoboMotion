"""Read an immutable supplement plus the indexed store. Run P101 only in a blank mount namespace."""
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.metadata
import gzip, hashlib, json, os, re, shutil, subprocess, sys, tarfile

VERSION='1290b41f26ed7ea9a9a160db67338219e06f6eb10d299f7a1701ba37323eb85b'
INDEX='5fda55e840f08bcd2c650a576c15e9c580e8315635d52b1c46c1a9cdc3f6d972'
PLAN='a2b1c0bb81648d282f00065b75d2bfae560007afc7486055615cd0886e46172d'
SCENE=Path('实验/P30W_仿真训练/手动双向三圈_20261212T100859Z')
ROOT=(Path.home() / 'Workspace/RoboDog')
RUNTIME=(Path.home() / 'miniconda3/envs/p30-sim2sim')
ISAAC=RUNTIME.with_name('isaaclab')/'lib/python3.11/site-packages'
AGENT=Path('Tools/patrol_agent/.venv/lib/python3.11/site-packages')
POST=('runs','events','joints','imu')
LIMIT=4*1024*1024

def require(ok,why):
    if not ok:raise ValueError(why)

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def relative(name):
    require(isinstance(name,str) and re.fullmatch(r'[^\\:\x00-\x1f]+',name),'path')
    p=Path(name)
    require(not p.is_absolute() and p.parts and '..' not in p.parts and p.as_posix()==name,'relative path')
    return p

def check_file(root,row):
    f=root/relative(row['path'])
    require(root.is_absolute() and root.resolve()==root and f.resolve()==f and f.is_file(),'file '+row['path'])
    require(f.stat().st_size==row['bytes'] and sha(f)==row['sha256'],'digest '+row['path'])
    return f

def verify_tree(root,rows):
    files=[check_file(root,r) for r in rows]
    require(files and len(files)==len(set(files)),'entries')
    seen=set()
    for f in root.rglob('*'):
        require(not f.is_symlink(),'alias')
        if f.is_dir():continue
        require(f.is_file(),'type')
        seen.add(f)
    require(set(files)==seen,'scope')
    return files

def safe_text(data):
    return not re.search(rb'(?i)(?:password|passwd|secret|api[_-]?key|token)[ \t]*[=:](?!\s*[A-Za-z_]\w*\()[ \t]*["\x27]?[^\s\x27"]{4}|Bearer\s+[A-Za-z0-9_-]{12}|BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY|ghp_[a-zA-Z0-9]{24,}|sk-[a-zA-Z0-9_-]{28,}|://[^/\s:]+:[^/\s@]+@',data)

def accepted(receipt,expected):
    q=receipt.get('summary',{})
    return (isinstance(q.get('home_mm'),(float,int)) and 0<=q['home_mm']<=80
            and q.get('invalid_steps')==q.get('invalid_restarts')==0 and receipt.get('offline') is True and receipt.get('same_trace') is True and
            all(receipt.get(k)==v for k,v in dict(mode='hybrid',arm='base',site='P101',status='完成').items()) and
            all(q.get(k)==v for k,v in dict(reason='complete',strict=1,trace=expected,tasks=20,steps=20,signed=3).items()))

def write(f,value):
    with f.open('x',encoding='utf-8') as dest:json.dump(value,dest,ensure_ascii=False,indent=2,sort_keys=True)

def read(f):
    return json.loads(f.read_bytes())

def record(f,relative_path):
    return dict(path=str(relative_path),sha256=sha(f),bytes=f.stat().st_size)

INPUTS='62aa3e24e3f382e6c549b1870cfd3acaedb2911fcf2222f564046e74cfffda69'
EXPECTED='98b31b22b568fc7e85108953c8baca802f15f8dc5d2c2826201366921c06b79a'

def pinned(root,rel,digest):
    f=root/rel
    require(f.resolve()==f and f.is_file() and sha(f)==digest,'manifest '+str(rel))
    return read(f)

def indexes(backup):
    idx=pinned(backup,Path('仿真增量')/VERSION/'仿真索引.json',INDEX)
    original=pinned(backup,Path('待传清单.json'),PLAN)
    require(original['capture_id']==idx['capture_id'],'capture mismatch')
    keys={f['source']:f for f in idx['files']}
    require(len(keys)==len(idx['files']),'duplicate')
    primary={}
    prefix='2026-12-12/运控/p30w-turn-20261212t100859z/索引/'
    for e in original['entries']:
        full=e['relative_to_authorized_root']
        if full.startswith(prefix):
            k=relative(full[len(prefix):]).as_posix()
            require(k not in primary,'primary duplicate')
            primary[k]=dict(path=k,bytes=e['bytes'],sha256=e['sha256'])
    return keys,primary

def verify_pg(backup,primary):
    """Read-only validation of compressed and plain payloads, without starting a DB server."""
    def item(name):return check_file(backup,primary['PostgreSQL/'+name])
    schema=read(item('schema.json'))
    proof=read(item('restore.json'))
    require(set(schema['tables'])==set(POST) and proof['run_id']==schema['run_id']
            and schema['sha256']==primary['全场母源.npz']['sha256'],'PostgreSQL capture')
    stats={}
    for k in POST:
        table=schema['tables'][k]
        p=item(k+'.copy.txt.gz')
        require(sha(p)==table['sha256'] and p.stat().st_size==table['bytes'],'gzip')
        rows=0
        h=hashlib.sha256()
        with gzip.open(p,'rb') as stream:
            for line in stream:
                require(line.endswith(b'\n') and line.count(b'\t')==len(table['columns'])-1,'copy structure')
                rows+=1;h.update(line)
        require(rows==table['rows']==proof['rows'][k] and h.hexdigest()==table['plain_sha256'],'COPY')
        stats[k]=dict(rows=rows,plain_sha256=h.hexdigest())
    return stats

def from_backup(backup,dest,rows,sim,primary):
    materialized=[]
    for r in rows:
        if r['kind'] not in ('master','simulation'):continue
        target=relative(r['path'])
        rel=target.relative_to(SCENE)
        if r['kind']=='master':
            meta=primary[rel.relative_to('备份').as_posix()]
            f=check_file(backup,meta)
        else:
            meta=sim[rel.as_posix()]
            src=Path('.仿真对象')/relative(meta['destination']).name
            f=check_file(backup,dict(meta,path=str(src)))
        require((r['sha256'],r['bytes'])==(meta['sha256'],meta['bytes']),'wrong archived input')
        (dest/target).parent.mkdir(parents=True,exist_ok=True)
        with f.open('rb') as a,(dest/target).open('xb') as b:shutil.copyfileobj(a,b)
        materialized.append(r)
    verify_tree(dest,materialized)
    return materialized

def supplement(kit,manifest,dest):
    tar=kit/'supplement.tar'
    require(tar.resolve()==tar and sha(tar)==manifest['supplement_sha256'],'supplement digest')
    expected={r['path']:r for r in manifest['rows'] if r['kind'] not in ('master','simulation')}
    with tarfile.open(tar,'r:') as ar:
        for rec in ar:
            require(rec.isfile() and rec.name in expected and rec.size<LIMIT,'entry')
            row=expected.pop(rec.name)
            require(rec.size==row['bytes'],'size')
            payload=ar.extractfile(rec).read()
            require(len(payload)==rec.size and hashlib.sha256(payload).hexdigest()==row['sha256']
                    and safe_text(payload),'supplement scan')
            name=dest/relative(rec.name)
            name.parent.mkdir(parents=True,exist_ok=True)
            require(name.parent.resolve()==name.parent,'alias')
            with name.open('xb') as f:f.write(payload)
    require(not expected,'missing entries')
    verify_tree(dest,manifest['rows'])

def sandbox(base,output):
    """Only recovered project, temporary trial area, installed libraries, private /proc and /dev."""
    b=['/usr/bin/bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv',
       '--proc','/proc','--dev','/dev','--tmpfs','/tmp','--tmpfs','/run',
       '--ro-bind','/usr','/usr','--symlink','usr/bin','/bin','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64']
    for p in [Path('/etc/ld.so.cache'),Path('/sys/devices/system/cpu'),RUNTIME,ISAAC/'onnxruntime',ISAAC/'yaml']:
        b.extend(['--ro-bind',str(p),str(p)])
    (base/AGENT).mkdir(exist_ok=True,parents=True)
    b.extend(['--ro-bind',str(base),str(ROOT),'--ro-bind',str(ROOT/AGENT),str(ROOT/AGENT),
              '--bind',str(output),'/run/result','--chdir',str(ROOT)])
    env=dict(PATH='/usr/bin:/bin',HOME='/home/operator',PYTHONNOUSERSITE='1',LC_ALL='C.UTF-8',
        PYTHONPATH=f'{ROOT}/Tools/p30w_motion:{ROOT}/Tools',TMPDIR='/run/result',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',LANGSMITH_TRACING='false',LANGCHAIN_TRACING_V2='false')
    for k,v in env.items():b.extend(['--setenv',k,v])
    return b+[str(RUNTIME/'bin/python'),'-B','-m','s2r_mission.operator','P101']

def check_runtime():
    groups=[(RUNTIME/'lib/python3.11/site-packages',('mujoco','numpy')),
            (ISAAC,('onnxruntime','pyyaml')),(ROOT/AGENT,('langgraph','langchain-core','pydantic'))]
    versions={}
    for folder,names in groups:
        group={d.name.lower():d.version for d in importlib.metadata.distributions(path=[str(folder)]) if d.name.lower() in names}
        require(set(group)==set(names),'runtime dependency')
        versions.update(group)
    versions['python']=subprocess.check_output([str(RUNTIME/'bin/python'),'-I','-B','-V'],text=True).strip()
    return versions

def missing_board(source,temp,manifest):
    """Omit the URDF only in a second, short-lived copy and verify no path falls through."""
    target=temp/'without-model'
    urdf,=[r for r in manifest['rows'] if r['path'].endswith('.urdf')]
    shutil.copytree(source,target,ignore=shutil.ignore_patterns(Path(urdf['path']).name))
    verify_tree(target,[r for r in manifest['rows'] if r!=urdf])
    output=temp/'without-result'
    output.mkdir()
    proc=subprocess.run(sandbox(target,output),capture_output=True,timeout=240,env=dict(PATH='/usr/bin:/bin'))
    require(proc.returncode!=0 and b'FileNotFoundError' in proc.stderr and
            urdf['path'].encode() in proc.stderr,'unexpected URDF negative control')
    return dict(exit=proc.returncode,status='missing URDF',sha256=urdf['sha256'])

def launch(base,output,with_kit):
    output.mkdir()
    cmd=sandbox(base,output)
    p=subprocess.run(cmd,capture_output=True,timeout=240,env=dict(PATH='/usr/bin:/bin'))
    stdout=p.stdout.decode()
    stderr=p.stderr.decode()
    if not with_kit:
        require(p.returncode!=0 and "No module named 's2r_mission'" in stderr,'negative control: '+stderr[-500:])
        return dict(exit=p.returncode,status='missing module s2r_mission')
    require(p.returncode==0,'execution: '+stdout[-400:]+' '+stderr[-1200:])
    receipt,=output.rglob('验收.json')
    route,=output.rglob('trace.npz')
    r=read(receipt)
    require(accepted(r,EXPECTED) and sha(route)==EXPECTED,'different physical trace')
    require(sha(receipt)=='9861e2bb26832979b4a3297b1520d4579c2ea8f4371ea1abe42a499b53ecd399','different signed events')
    require(len(r['acks'])==20 and len(r['photos'])==3 and sum(x['signed'] for x in r['photos'])==3,'receipts')
    return dict(exit=p.returncode,physical_trace=sha(route),receipt=sha(receipt),summary=r['summary'],
                receipt_count=len(r['acks']),signed=3,network='private namespace',stdout=stdout.splitlines())

def restore(backup,kit,out):
    require(not out.exists() and not out.is_symlink(),'existing report')
    manifest=pinned(kit,Path('inputs.json'),INPUTS)
    sim,primary=indexes(backup)
    pg=verify_pg(backup,primary)
    print('COPY validated', {k:x['rows'] for k,x in pg.items()},flush=True)
    with TemporaryDirectory() as td:
        temp=Path(td)
        dest=temp/'restored'
        dest.mkdir()
        imported=from_backup(backup,dest,manifest['rows'],sim,primary)
        print('archive-only inputs',len(imported),flush=True)
        negative=launch(dest,temp/'negative',False)
        print('archive-only result',negative,flush=True)
        supplement(kit,manifest,dest)
        print('restored inputs',len(manifest['rows']),flush=True)
        missing=missing_board(dest,temp,manifest)
        print('minus URDF',missing,flush=True)
        result=launch(dest,temp/'positive',True)
        verify_tree(dest,manifest['rows'])
        print('restored P101',result['physical_trace'],result['receipt_count'],result['signed'])
        write(out,dict(simulation_version=VERSION,archive_only=negative,by_kind=manifest['by_kind'],
                 archive_count=len(imported),supplement_sha256=manifest['supplement_sha256'],
                 inputs_sha256=INPUTS,postgres_copy=pg,restored=result,missing_urdf=missing,runtime=check_runtime(),remote=False))
    
if __name__=='__main__':restore(*(Path(v).absolute() for v in sys.argv[1:]))

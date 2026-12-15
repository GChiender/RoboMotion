"""Recreate one P30W input set and exact-package wheelhouse from the local caches."""
import base64,csv,io,hashlib,json,os,re,shutil,sys,tarfile,zipfile
from pathlib import Path
from importlib import metadata
from . import kit_build as build
from .kit_build import BASE,check,sha,emit,WORK,PREVIOUS,PROJECT
from packaging.utils import canonicalize_name
from packaging.tags import sys_tags

def retain(name):
    p=Path(name)
    if not name or p.is_absolute() or '..' in p.parts or '\\' in name or str(p)!=name:
        return False
    if p.suffix in {'.pyc','.pyo'} or '__pycache__' in p.parts:
        return False
    if p.parts[0].endswith('.dist-info') and p.name in {
            'INSTALLER','direct_url.json','RECORD','REQUESTED','RECORD.jws','RECORD.p7s'}:
        return False
    return True

def conda(kit):
    target=kit/'conda'
    target.mkdir(parents=True)
    rows=[]
    entries=['@EXPLICIT']
    for f in sorted((BASE/'envs/p30-sim2sim/conda-meta').glob('*.json')):
        meta=json.loads(f.read_text())
        name=meta['fn']
        check(Path(name).name==name and name.endswith('.conda'),'unsafe package')
        src=BASE/'pkgs'/name
        check(src.resolve()==src and sha(src)==meta['sha256'],'conda cache mismatch')
        dst=target/name
        with src.open('rb') as a,dst.open('xb') as b:shutil.copyfileobj(a,b)
        check(sha(dst)==meta['sha256'],'copy mismatch')
        rows.append(dict(package=meta['name'],version=meta['version'],source='conda_cache',
                         archive=name,bytes=dst.stat().st_size,sha256=meta['sha256']))
        entries.append('file:///archives/'+name+'#'+meta['sha256'])
    check(len(rows)==32,'different base')
    with (target/'explicit.txt').open('x') as stream:print(*entries,sep='\n',file=stream)
    emit(kit/'基础包.csv',rows)
    print('base packages',len(rows))

ROOTS={'python':BASE/'envs/p30-sim2sim/lib/python3.11/site-packages',
       'agent':PROJECT/'Tools/patrol_agent/.venv/lib/python3.11/site-packages',
       'isaac':BASE/'envs/isaaclab/lib/python3.11/site-packages'}

def distributions():
    all_dist={label:{canonicalize_name(d.name):d for d in metadata.distributions(path=[str(root)])}
              for label,root in ROOTS.items()}
    with (PREVIOUS/'包版本.csv').open(encoding='utf-8-sig') as stream:
        required={canonicalize_name(r['package']):(r['mount'],r['version']) for r in csv.DictReader(stream)}
    for mount,deps in [('python','absl-py etils pyopengl fsspec zipp'),('agent','langgraph-prebuilt httpcore2 truststore h11 httpcore'),
                       ('isaac','flatbuffers protobuf')]:
        for name in deps.split():
            required[name]=(mount,all_dist[mount][name].version)
    for name,(mount,version) in sorted(required.items()):
        dist=all_dist[mount][name]
        check(dist.version==version,'wrong installation')
        if name not in ('packaging','setuptools'):
            yield name,mount,dist

def checked_bytes(data,record):
    actual=base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
    check(record=='sha256='+actual,'RECORD digest mismatch')
    return data

def installed(root,dist):
    exports={}
    index=None
    for file in dist.files:
        key=str(file)
        if not retain(key):
            continue
        p=root/key
        check(p.resolve()==p and p.is_file(),'unsafe source '+dist.name)
        check(file.hash is not None and file.size==p.stat().st_size,'unattested file '+key)
        exports[key]=checked_bytes(p.read_bytes(),file.hash.mode+'='+file.hash.value)
        if key.endswith('.dist-info/WHEEL'):index=key.split('/')[0]
    check(index is not None and index+'/METADATA' in exports,'missing wheel metadata')
    return index,exports

def cached(available):
    tags={str(tag) for tag in sys_tags()}
    picks={}
    candidates=(Path.home()/'.cache/pip').rglob('*')
    for f in sorted(candidates):
        if f.suffix not in {'.body','.whl'} or f.is_symlink() or not zipfile.is_zipfile(f):continue
        with zipfile.ZipFile(f) as whl:
            for p in whl.namelist():
                if not p.endswith('.dist-info/WHEEL'):continue
                index=p.split('/')[0]
                if index not in available:continue
                labels=re.findall('^Tag: (.+)$',whl.read(p).decode(),re.M)
                if tags.intersection(labels):
                    picks.setdefault(index,[]).append(f)
    return picks

def choose(record,sources):
    for path in sources:
        with zipfile.ZipFile(path) as z:
            paths=[m.filename for m in z.infolist() if not m.is_dir()]
            if len(paths)!=len(set(paths)):continue
            ignored=[name for name in paths if not retain(name)]
            # This specific cached NumPy wheel ships one upstream bytecode file.
            # Bind that exception to the complete archived wheel, never to a name alone.
            cachefile='numpy/distutils/__pycache__/conv_template.cpython-311.pyc'
            numpy=(cachefile in ignored and sha(path)=='666dbfb6ec68962c033a450943ded891bed2d54e6755e35e5835d63f4f6931d5')
            extra=[key for key in ignored if not (numpy and key==cachefile)]
            if len(extra)!=1 or not re.fullmatch(r'[A-Za-z0-9._+-]+[.]dist-info/RECORD',extra[0]):continue
            if any(not retain(m.filename[:-1]) and not (numpy and m.filename=='numpy/distutils/__pycache__/') for m in z.infolist() if m.is_dir()):continue
            if any((m.external_attr >> 16) & 0o170000 == 0o120000 for m in z.infolist()):continue
            if set(paths)-set(ignored)!=set(record):continue
            if all(z.read(k)==v for k,v in record.items()):
                return path
    return None

def rebuild(exports,folder,dest):
    rows=[]
    def add(z,k,v):
        entry=zipfile.ZipInfo(k)
        entry.compress_type=zipfile.ZIP_DEFLATED
        entry.external_attr=0o100644<<16
        z.writestr(entry,v,compresslevel=2)
    with zipfile.ZipFile(dest,'x') as z:
        for k,v in sorted(exports.items()):
            add(z,k,v)
            h=base64.urlsafe_b64encode(hashlib.sha256(v).digest()).decode().rstrip('=')
            rows.append([k,'sha256='+h,str(len(v))])
        index=folder+'/RECORD'
        rows.append([index,'',''])
        buf=io.StringIO()
        csv.writer(buf,lineterminator='\n').writerows(rows)
        add(z,index,buf.getvalue().encode())

def wheels(kit):
    wheelhouse=kit/'wheels'
    wheelhouse.mkdir()
    chosen=list(distributions())
    available={next(str(p).split('/')[0] for p in dist.files if str(p).endswith('.dist-info/WHEEL'))
               for name,mount,dist in chosen}
    cache=cached(available)
    tags={str(tag) for tag in sys_tags()}
    rows=[]
    for name,mount,dist in chosen:
        index,exports=installed(ROOTS[mount],dist)
        wheelspec=exports[index+'/WHEEL'].decode()
        compatible=[tag for tag in re.findall('^Tag: (.+)$',wheelspec,re.M) if tag in tags]
        check(compatible,'wrong tag '+name)
        archive=index.removesuffix('.dist-info')+'-'+compatible[0]+'.whl'
        outfile=wheelhouse/archive
        candidate=choose(exports,cache.get(index,[]))
        if candidate:
            with candidate.open('rb') as src,outfile.open('xb') as dest:shutil.copyfileobj(src,dest)
        else:
            rebuild(exports,index,outfile)
        check(choose(exports,[outfile])==outfile,'mismatch')
        row=dict(package=name,version=dist.version,source='pip_cache' if candidate else 'record_rebuilt',
                 archive=archive,bytes=outfile.stat().st_size,sha256=sha(outfile),members=len(exports))
        rows.append(row)
        print(name,row['source'],flush=True)
    emit(kit/'依赖包.csv',rows)
    with (wheelhouse/'requirements.txt').open('x') as f:
        for row in rows:
            print(row['package']+'=='+row['version']+' --hash=sha256:'+row['sha256'],file=f)

def sources(kit):
    from s2r_watch.pack_inventory import classify,safe_text
    from s2r_watch.pack_replay import FILES,KIT
    table=PREVIOUS/'直接依赖.csv'
    check(sha(table)==FILES,'historical manifest')
    with table.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    with (kit/'直接依赖.csv').open('xb') as dst:dst.write(table.read_bytes())
    with tarfile.open(kit/'local.tar','x:',format=tarfile.PAX_FORMAT) as out:
        for rec in rows:
            if rec['archive']=='1':continue
            kind,source,alias=classify(rec['path'])
            check(not alias and source==source.resolve() and kind==rec['kind'],'invalid source')
            data=source.read_bytes()
            check(safe_text(data) and hashlib.sha256(data).hexdigest()==rec['sha256'],'source differs')
            item=tarfile.TarInfo(rec['path'])
            item.size=len(data)
            item.mode=0o400
            out.addfile(item,io.BytesIO(data))
    check(sha(kit/'local.tar')==KIT,'supplement differs')
    print('reconstructed 305 project files')

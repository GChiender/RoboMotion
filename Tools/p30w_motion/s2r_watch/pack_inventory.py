"""Freeze only files observed in a selected run. No credential store or raw camera files."""
from collections import Counter
from contextlib import closing
from pathlib import Path
from hashlib import sha256
import importlib.metadata as metadata
import sys,os,sqlite3,tarfile,csv,json,io
from . import pack_scan as scan
from .pack_scan import ROOT,SCENE,AGENT,WORK,TASK,BOARD,BASE,HISTORY,ENGINE,DB_PIN,relative,sha,read,require
from s2r_horizon.portable import safe_text,check_runtime
FROZEN=ROOT/SCENE/'备份'
PREV=WORK/'unit_tests/task_p30w_s2r_horizon/portable/frozen'
BLIND='d44e8010783e2c68bea1f8ea8a61ca32cdffd3c11723805fc1c5ffc54111e4e3'
HORIZON='221130a8e3d68823937bb55bef29a0ff8a0dacef107ceae68edef49098149f89'
MASTER='2026-12-12/运控/p30w-turn-20261212t100859z/索引/全场母源.npz'
MD={'frontier':('external.md','policy.md','plan.md'),'mission':('plan.md','holdout.md'),
    'horizon':('plan.md',),'precision':('plan.md',),'reserve':('plan.md',),
    'blind':('plan.md','候位计划.md'),'impact':('plan.md',),'visibility':('plan.md',)}
ALIAS={'frontier':'接近串联01','reserve':'横穿余量01','blind':'盲口观察01','impact':'突现制动01','visibility':'交付余量01'}
def emit(file,rows):
    with file.open('x',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def classify(name):
    rel=relative(name)
    if scan.is_source(name):
        return 'python',WORK/rel,''
    if rel.parent==Path('Tools/patrol_agent') and rel.name in ENGINE:
        return 'agent',ROOT/rel,''
    if rel.is_relative_to(BOARD) and 'HW0D3' in rel.parts and rel.name in {
            'p30w_c0_hw0d3.urdf','p30w_c0_hw0d3.xml','scene.xml','joint_info.yaml',
            'locomotion.yaml','policy.yaml','stand.yaml','policy.onnx','stand.onnx'}:
        return 'board',ROOT/rel,''
    if rel.is_relative_to(HISTORY) and rel.suffix=='.json':
        return 'calibration',ROOT/rel,''
    if rel==SCENE/'备份/全场母源.npz':
        return 'master',ROOT/rel,MASTER
    if rel.is_relative_to(SCENE/'视觉') and (
          rel.suffix in {'.json','.npz','.jsonl','.md','.csv'} or rel.name=='SHA256SUMS'):
        return 'simulation',ROOT/rel,str(rel.relative_to(SCENE))
    for name,filenames in MD.items():
        base=Path('unit_tests/task_p30w_s2r_'+name+'/main')
        if rel.parent==base and rel.name in filenames:
            alias='视觉/'+ALIAS[name]+'/'+rel.name if name in ALIAS else ''
            if name=='frontier' and rel.name=='plan.md':
                alias='视觉/巡检新图01/计划.md'
            return 'plan',WORK/rel,alias
    if rel in (BASE/'候位/设计.json',BASE/'候位/early/lookout/N415-run.json'):
        return 'fixture',WORK/rel,'视觉/盲口观察01/'+str(rel.relative_to(BASE))
    raise ValueError('unapproved path')

def archived():
    db=WORK/BASE/'备份目录.sqlite3'
    require(db.is_file() and db.resolve()==db and sha(db)==DB_PIN,'wrong 33-batch database')
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)) as conn:
        require(conn.execute('PRAGMA integrity_check').fetchone()==('ok',),'bad inventory')
        keys={k:(h,n) for k,h,n in conn.execute("SELECT path,sha256,bytes FROM objects WHERE kind='payload'")}
    files={MASTER:(MASTER,*keys[MASTER])}
    versions={}
    for key,(h,n) in sorted(keys.items()):
        if not key.endswith('/仿真索引.json'):
            continue
        version=relative(key).parent.name
        src=FROZEN/'仿真增量'/version/'仿真索引.json'
        require(src.resolve()==src and sha(src)==h and src.stat().st_size==n,'wrong version index')
        versions[version]=h
        for row in read(src)['files']:
            mapped=(row['destination'],row['sha256'],row['bytes'])
            require(keys[mapped[0]]==mapped[1:] and files.setdefault(row['source'],mapped)==mapped,'ambiguous projection')
    require(len(versions)==30 and len(keys)==52440,'unrecognized version count')
    return files

def archive_hit(name,sha256,n,known):
    if not name:
        return ''
    dest,h,size=known[name]
    require((sha256,n)==(h,size),'different archived bytes')
    return dest

def members(tar,expected,needed):
    require(tar.resolve()==tar and sha(tar)==expected,'wrong local pack')
    values={}
    with tarfile.open(tar,'r:*') as content:
        for member in content:
            if member.name in needed:
                require(member.isfile() and member.name not in values,'unexpected archive entry')
                with content.extractfile(member) as f:values[member.name]=sha256(f.read()).hexdigest()
    return values

def collect(files,summary,kit):
    names=sorted(str(p.relative_to(ROOT)) for p in files if p.is_relative_to(ROOT) and not p.is_relative_to(ROOT/AGENT))
    require(len(names)==len(set(names))==403,'project dependency count changed')
    prev=members(PREV/'supplement.tar',HORIZON,set(names))
    blind=members(WORK/BASE.parent/'复验源码和测试.tar.gz',BLIND,set(names))
    known=archived()
    rows=[]
    with tarfile.open(kit,'x:',format=tarfile.PAX_FORMAT) as bundle:
        for name in names:
            kind,origin,alias=classify(name)
            require(origin.resolve()==origin and origin.is_file(),'source alias')
            h,n=sha(origin),origin.stat().st_size
            dest=archive_hit(alias,h,n,known)
            if not dest:
                require(n<4*1024*1024 and kind in ('plan','board','calibration','python','agent'),'bad supplement')
                data=origin.read_bytes()
                require(safe_text(data) and sha256(data).hexdigest()==h,'unsafe supplement')
                item=tarfile.TarInfo(name)
                item.size=n
                item.mode=0o400
                bundle.addfile(item,io.BytesIO(data))
            rows.append(dict(path=name,kind=kind,archive=int(bool(dest)),archive_key=dest,bytes=n,
                             sha256=h,p101=int(prev.get(name)==h),blind=int(blind.get(name)==h)))
    emit(summary/'直接依赖.csv',rows)
    print('all',Counter(r['kind'] for r in rows))
    print('external',Counter(r['kind'] for r in rows if not r['archive']))
    print('kit',sha(kit),kit.stat().st_size,'table',sha(summary/'直接依赖.csv'))

if __name__=='__main__':
    os.umask(0o077)
    trace,folder=map(Path,sys.argv[1:])
    folder.mkdir()
    collect(scan.successful(trace),folder,folder/'local.tar')

RUNSETS={'python':scan.RUNTIME,'agent':ROOT/AGENT,'isaac':scan.ISAAC,
         'system':Path('/usr/lib'),'system64':Path('/usr/lib64')}

def runtime(files,out):
    targets=set()
    for file in files+[scan.RUNTIME/'bin/python']:
        if file.is_relative_to('/lib'):
            file=Path('/usr/lib')/file.relative_to('/lib')
        if not file.is_file():
            continue
        for name,root in RUNSETS.items():
            if file.is_relative_to(root):
                target=file.resolve()
                rel=target.relative_to(root.resolve())
                targets.add((name,str(rel)))
                break
    docs=[]
    for label,r in sorted(targets):
        f=RUNSETS[label]/relative(r)
        docs.append(dict(mount=label,path=r,bytes=f.stat().st_size,sha256=sha(f)))
    emit(out/'运行文件.csv',docs)
    found=[]
    for name,lib in [('python',scan.RUNTIME/'lib/python3.11/site-packages'),('agent',ROOT/AGENT),('isaac',scan.ISAAC)]:
        rels={str((RUNSETS[name]/r).relative_to(lib)) for tag,r in targets if tag==name and
              (RUNSETS[name]/r).is_relative_to(lib)}
        for dist in metadata.distributions(path=[str(lib)]):
            used=0
            for k in dist.files or ():
                parts=k.parts
                if not parts or parts[0].endswith(('.dist-info','.egg-info')):continue
                if str(k) in rels:used+=1
                elif k.suffix=='.py' and str(Path(scan.importlib.util.cache_from_source(str(k)))) in rels:
                    used+=1
            if used:
                found.append(dict(mount=name,package=dist.name,version=dist.version))
    rows=sorted(found,key=lambda r:(r['mount'],r['package']))
    emit(out/'包版本.csv',rows)
    print('host runtime',len(rows),'distributions',len(docs),'files',Counter(t['mount'] for t in docs))

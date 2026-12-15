"""Offline append-only mirror for seven named onboard recordings. Never exports media."""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
from tempfile import TemporaryDirectory
import re,os,json,csv,stat,time,sys,shutil
SRC=(Path.home() / 'Workspace/RoboDog/实验/P30W_运动采集')
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_endtour/main'
STORE=Path.home()/'.local/share/robodog-p30w-offline'
VERSION='recordings-20261212-01'
ROOT=STORE/VERSION
SESS=dict(A='步控_20261211T092739_087264209Z',B='步控_20261212T020144_818778464Z',
 C='步控_20261212T022002_376950376Z',D='手动双向三圈_20261212T100859Z',
 E='静态只读_20261212T092625Z',F='静态双摄_20261212T092827Z',G='三圈前检_20261212T095912Z')
LIMIT=112*1024*1024
CHUNK=1024*1024

def require(ok,msg):
    if not ok:raise ValueError(msg)

def kind(p):
    if re.fullmatch(r'(?:(?:定向遥测实录|独立遥测链路|定向遥测)/)?raw/[0-9]{6}[.]jsonl[.]gz',p):return 'telemetry'
    m=re.fullmatch(r'同步影像/(video[02])/[0-9]{7}[.](mjpg|jsonl)',p)
    if m:return m[1]+('_time' if m[2]=='jsonl' else '')
    if re.fullmatch(r'自动补录/[\u4e00-\u9fff0-9_]+/commands[.]jsonl',p):return 'commands'
    if p=='raw/000030.jsonl.gz.partial':return 'partial'
    if p in ('定向遥测/接收边沿.bin','定向遥测实录/接收边沿.bin'):return 'arrival'
    if p=='速度控制权/候选速度原包.jsonl':return 'joystick'
    if p=='markers.jsonl':return 'markers'

def allowed(s,p):return s in SESS and kind(p) is not None and (s=='B' or kind(p)!='partial')

def pick():
    for sid,session in SESS.items():
        root=SRC/session
        require(root.is_dir() and root.resolve()==root,'missing root')
        for file in sorted(root.rglob('*')):
            rel=file.relative_to(root).as_posix()
            if allowed(sid,rel):
                require(file.resolve()==file and file.is_file(),'not regular')
                yield sid,rel,kind(rel),file

def digest(f):
    h=sha256()
    with f.open('rb') as stream:
        while b:=stream.read(CHUNK):h.update(b)
    return h.hexdigest()

def copy(src,dest,expected=None):
    require(src.resolve()==src and src.is_file() and dest.resolve()==dest and not dest.is_symlink(),'alias')
    dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    require(dest.parent==dest.parent.resolve(),'alias')
    meta=lambda f:(f.st_dev,f.st_ino,f.st_size,f.st_mtime_ns,f.st_ctime_ns)
    before=meta(src.stat())
    h=sha256();size=0;start=time.monotonic()
    with os.fdopen(os.open(src,os.O_RDONLY|os.O_NOFOLLOW),'rb') as data:
        require(meta(os.fstat(data.fileno()))==before,'opened another source')
        with os.fdopen(os.open(dest,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o400),'wb') as out:
            while b:=data.read(CHUNK):
                size+=len(b);out.write(b);h.update(b)
                wait=start+size/LIMIT-time.monotonic()
                if wait>.004:time.sleep(wait)
            out.flush();os.fsync(out.fileno())
        require(meta(os.fstat(data.fileno()))==before==meta(src.stat()),'changed input')
    info=(size,h.hexdigest())
    require(size==before[2] and (expected is None or info==expected) and
        not src.samefile(dest) and dest.stat().st_size==size and digest(dest)==info[1],'readback')
    return info

def counters(items):
    out=defaultdict(lambda:[0,0])
    for r in items:
        a=out[r['sid'],r['category']];a[0]+=1;a[1]+=r['bytes']
    return [dict(sid=s,category=k,count=n,bytes=b) for (s,k),(n,b) in sorted(out.items())]

def exclusive(f,data):
    with f.open('x',encoding='utf8') as stream:
        json.dump(data,stream,ensure_ascii=False,sort_keys=True,indent=1)
        stream.flush();os.fsync(stream.fileno())
    f.chmod(0o400)

def layout(items):
    raw=[r for r in items if r['category']=='telemetry' or r['category'].startswith('video')]
    counts=lambda q:(len(q),sum(r['bytes'] for r in q))
    total=counts(raw)
    require(counts([r for r in raw if r['sid']!='D'])==(4208,42458953716)
        and counts([r for r in raw if r['sid']=='D'])==(140,1595233167),'unexpected core scope')
    require(counts([r for r in items if r['category']=='partial'])==(1,2111722),'partial')
    keys={(r['sid'],r['rel']) for r in items}
    require(len(items)==len(keys) and all((s,p[:-4]+'jsonl') in keys for s,p in keys if p.endswith('.mjpg')),'unpaired')
    for i,r in enumerate(items):
        require(allowed(r['sid'],r['rel']) and r['category']==kind(r['rel']) and r['id']==i
            and type(r['bytes']) is int and r['bytes']>=0 and re.fullmatch('[0-9a-f]{64}',r['sha256']),'manifest row')
    return dict(files=len(items),bytes=counts(items)[1],raw=total[0],raw_bytes=total[1],partial=1,
        extra=len(items)-len(raw)-1,remote=False,scope='local original stream whitelist')

def private():
    require(STORE.resolve()==STORE and STORE.parent.is_dir(),'store')
    STORE.mkdir(mode=0o700,exist_ok=True)
    require((STORE.stat().st_mode&0o777)==0o700 and STORE.stat().st_uid==os.getuid(),'permissions')
    require(shutil.disk_usage(STORE).free>105*1024**3,'free space')
    require(ROOT.resolve()==ROOT,'destination')

def build():
    private()
    todo=list(pick())
    rows=[dict(sid=s,rel=p,category=k,id=i,bytes=f.stat().st_size,sha256='0'*64) for i,(s,p,k,f) in enumerate(todo)]
    print(layout(rows),flush=True)
    ROOT.mkdir(mode=0o700)
    for r,(_,_,_,f) in zip(rows,todo,strict=True):
        n,h=copy(f,ROOT/'objects'/f"{r['id']:06d}")
        require(n==r['bytes'],'changed size');r['sha256']=h
        if r['id']%250==0:print('verified',r['id']+1,flush=True)
    result=layout(rows)
    exclusive(ROOT/'manifest.json',rows)
    receipt=dict(**result,sha256=digest(ROOT/'manifest.json'),version=VERSION)
    exclusive(ROOT/'receipt.json',receipt)
    exclusive(HERE/'本地原始锚点.json',receipt)
    print(receipt,flush=True)

def restore(out,anchor):
    private()
    receipt=json.loads(anchor.read_text())
    f=ROOT/'manifest.json'
    require(f.resolve()==f and receipt['version']==VERSION and digest(f)==receipt['sha256']
          and json.loads((ROOT/'receipt.json').read_text())==receipt,'wrong snapshot')
    items=json.loads(f.read_text())
    require(dict(**layout(items),sha256=receipt['sha256'],version=VERSION)==receipt,'counts')
    require(out.resolve()==out and not out.exists(),'new local destination required')
    out.mkdir(mode=0o700)
    for r in items:
        scope='isolated' if r['category']=='partial' else 'recordings'
        dest=out/scope/SESS[r['sid']]/r['rel']
        copy(ROOT/'objects'/f"{r['id']:06d}",dest,(r['bytes'],r['sha256']))
        if r['id']%250==0:print('restored',r['id']+1,flush=True)
    require(sum(f.is_file() for f in out.rglob('*'))==len(items),'restore count')
    return items,receipt

def test():
    private()
    with TemporaryDirectory(dir=STORE,prefix='check_') as folder:
        items,receipt=restore(Path(folder)/'restored',HERE/'本地原始锚点.json')
        require(layout(items)['bytes']==receipt['bytes'],'restore size')
        print('all restored',receipt,flush=True)
    return receipt,items

def publish():
    receipt,items=test()
    path=HERE/'原始恢复';path.mkdir(mode=0o700)
    for name,rows in [('分类',counters(items)),('清单',items)]:
        with (path/(name+'.csv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    exclusive(path/'回读.json',dict(receipt,restored=receipt['files'],verified_bytes=receipt['bytes']))
if __name__=='__main__':
    os.umask(0o077)
    {'build':build,'publish':publish,'test':test}[sys.argv[1]]()

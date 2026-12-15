"""Probe and execute the N415 one-route experiment without mounting any existing user environment."""
from pathlib import Path
import csv,json,sys,tarfile,os,shutil
from tempfile import TemporaryDirectory
from kit_build import PROJECT,sha,check,command,execute,run,emit
SOURCE=PROJECT/'实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/备份'
FILES='70b60be44a3e5f76cf308a76eae80a7c3adf7715d0e8eeeec8b1e93068dd92d8'
KIT='6ceab26b5cfeb669da4cb463911576ce80709b728a9d66b661fd79b3d2b40b45'
ACCEPT='27a56e699c2c9847c0369b6353c857ff5b57dd55df6c116e9ad1198a3762d37e'
TRACE='309479dc158e27c1a3659b5c7837e25bbd58f12b0a3df6f8d40c5811358ed737'
MASTER='2026-12-12/运控/p30w-turn-20261212t100859z/索引/全场母源.npz'
def regular(path,digest):
    check(path.resolve()==path.absolute() and path.is_file() and sha(path)==digest,'wrong file '+path.name)
def safe(name):
    p=Path(name)
    check(p.parts and not p.is_absolute() and '..' not in p.parts and str(p)==name
          and not any(ord(c)<32 or c in '\\:' for c in name),'invalid path')
    return p
def write(root,row,src):
    f=root/safe(row['path'])
    check(f.resolve()==f.absolute(),'alias')
    f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('xb') as stream:shutil.copyfileobj(src,stream)
    regular(f,row['sha256'])
    f.chmod(0o400)

def recover(kit,root):
    root.mkdir(mode=0o700)
    regular(kit/'直接依赖.csv',FILES)
    regular(kit/'local.tar',KIT)
    with (kit/'直接依赖.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    index={r['path']:r for r in rows if r['archive']=='0'}
    check(len(index)==305 and len(rows)==403,'count')
    for row in rows:
        if row['archive']=='0':continue
        key=safe(row['archive_key'])
        origin=SOURCE/('全场母源.npz' if str(key)==MASTER else '.仿真对象/'+key.name)
        check(origin.absolute()==origin.resolve() and origin.is_file(),'source alias')
        with origin.open('rb') as stream:write(root,row,stream)
    with tarfile.open(kit/'local.tar','r:') as tar:
        for item in tar:
            check(item.isfile() and item.name in index and item.size<4194304,'extra file')
            with tar.extractfile(item) as stream:write(root,index.pop(item.name),stream)
    check(not index and len([p for p in root.rglob('*') if p.is_file()])==403,'missing project files')

def clean(blank,root,dest):
    mounts=[('--ro-bind',blank,'/opt/p30'),('--ro-bind',root,PROJECT),('--bind',dest,'/run/result')]
    env=dict(HOME='/home/operator',PYTHONPATH=f'{PROJECT}/Tools/p30w_motion:{PROJECT}/Tools',TMPDIR='/run/result')
    return command(mounts,env)+['--chdir',str(PROJECT),'/opt/p30/bin/python','-Bu']

PROBE="""
import sys,os,json,importlib
assert sys.prefix=='/opt/p30'
assert all(not os.path.exists(p) for p in ['/home/operator/miniconda3','/home/operator/Workspace/RoboDog/Tools/patrol_agent/.venv','/home/operator/.cache'])
mods=['mujoco','numpy','langgraph.graph','langchain_core','yaml','onnxruntime','PIL']
active={}
for k in mods:
 m=importlib.import_module(k)
 assert m.__file__.startswith('/opt/p30/')
 active[k]=m.__file__.split('/opt/p30/')[1]
print(json.dumps({'prefix':sys.prefix,'python':sys.version.split()[0],'active':active},sort_keys=True))
"""

def verify(out):
    rec,=out.rglob('验收.json')
    regular(rec,ACCEPT)
    payload=json.loads(rec.read_text())
    proof=payload['proof']
    row=payload['row']
    check(payload['offline'] and payload['match'] and payload['exit_status']==0 and row['trace']==TRACE
          and row['steps']=='20' and row['signed']=='3' and row['before_entry']=='1','incomplete mission')
    expected=dict(proof['record'],pose=proof['pose'])
    for key,name in [('trace','trace.npz'),('pose','N415-body.npz'),('exposure','N415-rgb.npz'),
                     ('samples','N415-samples.json'),('result','N415.json')]:
        path,=out.rglob(name)
        regular(path,expected[key])
    return dict(acceptance=ACCEPT,checksums=expected,
                score={k:row[k] for k in ('steps','signed','before_entry','gap_mm','home_mm','overlap_ms')})

def trial(kit,blank,output):
    with TemporaryDirectory(dir=output.parent) as raw:
        temp=Path(raw)
        root=temp/'project'
        recover(kit,root)
        dest=temp/'result'
        dest.mkdir()
        cmd=clean(blank,root,dest)
        probe=json.loads(run(cmd+['-c',PROBE]).strip().splitlines()[-1])
        print('verified',probe['python'],len(probe['active']),'isolated imports',flush=True)
        start=['-m','s2r_blind.replay','bay','N415','early','lookout']
        msg=run(cmd+start)
        print(msg.splitlines()[-1],flush=True)
        answer=verify(dest)
        answer['environment']=probe
        with output.open('x') as f:print(json.dumps(answer,indent=2,ensure_ascii=False),file=f)

if __name__=='__main__':
    os.umask(0o077)
    trial(*[Path(s).absolute() for s in sys.argv[1:]])

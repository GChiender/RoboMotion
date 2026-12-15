"""Self-contained host launcher. Run under Python -I -B, without importing project code."""
from pathlib import Path
from hashlib import sha256,file_digest
from tempfile import TemporaryDirectory
import csv,json,os,shutil,subprocess,sys,tarfile

ROOT=(Path.home() / 'Workspace/RoboDog')
RUNTIME=(Path.home() / 'miniconda3/envs/p30-sim2sim')
ISAAC=RUNTIME.with_name('isaaclab')/'lib/python3.11/site-packages'
AGENT=ROOT/'Tools/patrol_agent/.venv/lib/python3.11/site-packages'
CASE=['bay','N415','early','lookout']
TRACE='309479dc158e27c1a3659b5c7837e25bbd58f12b0a3df6f8d40c5811358ed737'
ACCEPT='27a56e699c2c9847c0369b6353c857ff5b57dd55df6c116e9ad1198a3762d37e'
FILES='70b60be44a3e5f76cf308a76eae80a7c3adf7715d0e8eeeec8b1e93068dd92d8'
KIT='6ceab26b5cfeb669da4cb463911576ce80709b728a9d66b661fd79b3d2b40b45'
MASTER='2026-12-12/运控/p30w-turn-20261212t100859z/索引/全场母源.npz'
PREFIX='2026-12-12/运控/p30w-turn-20261212t100859z/仿真/对象/'

def check(cond,why):
    if not cond:
        raise ValueError(why)

def digest(f):
    check(f.resolve()==f.absolute() and f.is_file(),'not a regular input')
    with f.open('rb') as s:return file_digest(s,'sha256').hexdigest()

def safe(key):
    p=Path(key)
    check(p.parts and not p.is_absolute() and '..' not in p.parts and str(p)==key and
          not any(c in '\\:' or ord(c)<32 for c in key),'invalid relative key')
    return p

def name_of(key):
    name=safe(key)
    if key==MASTER:
        return Path('全场母源.npz')
    check(str(name.parent)+'/'==PREFIX,'unexpected object')
    return Path('.仿真对象')/name.name

def load_inputs(kit):
    f=kit/'直接依赖.csv'
    check(digest(f)==FILES,'changed dependency list')
    with f.open(encoding='utf-8-sig') as stream:rows=list(csv.DictReader(stream))
    check(len(set(r['path'] for r in rows))==len(rows)==403,'wrong number of files')
    return rows

def deposit(base,src,row):
    target=base/safe(row['path'])
    target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    check(target.resolve()==target.absolute(),'aliased destination')
    with target.open('xb') as writer:shutil.copyfileobj(src,writer)
    check(target.stat().st_size==int(row['bytes']) and digest(target)==row['sha256'],'changed object')
    target.chmod(0o400)

def copy_archive(source,project,rows):
    for row in rows:
        if row['archive']=='1':
            path=source/name_of(row['archive_key'])
            check(path.absolute()==path.resolve() and path.is_file(),'archive alias')
            with path.open('rb') as stream:deposit(project,stream,row)

def supplement(kit,root,rows):
    wanted={r['path']:r for r in rows if r['archive']=='0'}
    tar=kit/'local.tar'
    check(digest(tar)==KIT,'changed supplement')
    with tarfile.open(tar,'r:') as ar:
        for member in ar:
            check(member.isfile() and member.name in wanted and member.size<4*1024*1024,'unsafe member')
            with ar.extractfile(member) as src:deposit(root,src,wanted.pop(member.name))
    check(not wanted,'incomplete supplement')

def launch(root,dest,omit=None):
    dest.mkdir()
    cmd=['/usr/bin/bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv',
        '--proc','/proc','--dev','/dev','--tmpfs','/tmp','--tmpfs','/run',
        '--ro-bind','/usr','/usr','--symlink','usr/bin','/bin','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64']
    for path in [Path('/etc/ld.so.cache'),Path('/sys/devices/system/cpu'),RUNTIME,ISAAC/'onnxruntime',ISAAC/'yaml']:
        if omit!=path:cmd+=['--ro-bind',str(path),str(path)]
    (root/AGENT.relative_to(ROOT)).mkdir(parents=True,exist_ok=True)
    cmd+=['--ro-bind',str(root),str(ROOT)]
    if omit!=AGENT:cmd+=['--ro-bind',str(AGENT),str(AGENT)]
    cmd+=['--bind',str(dest),'/run/result','--chdir',str(ROOT)]
    env=dict(PATH='/usr/bin:/bin',HOME='/home/operator',PYTHONNOUSERSITE='1',LC_ALL='C.UTF-8',
            PYTHONPATH=f'{ROOT}/Tools/p30w_motion:{ROOT}/Tools',TMPDIR='/run/result',
            OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1',LANGSMITH_TRACING='false',LANGCHAIN_TRACING_V2='false')
    for k,v in env.items():cmd+=['--setenv',k,v]
    cmd+=[str(RUNTIME/'bin/python'),'-Bu','-m','s2r_blind.replay',*CASE]
    return subprocess.run(cmd,capture_output=True,timeout=180,env={'PATH':'/usr/bin:/bin'})

def receipt(dest):
    f,=dest.rglob('验收.json')
    check(digest(f)==ACCEPT,'different acceptance record')
    result=json.loads(f.read_text())
    row=result['row']
    check(result['offline'] is True and result['match'] is True and result['case']==CASE
          and result['exit_status']==0 and row['trace']==TRACE and row['signed']=='3'
          and row['steps']=='20' and row['before_entry']=='1' and row['strict']=='1','failed mission')
    expected=dict(result['proof']['record'],pose=result['proof']['pose'])
    for key,name in [('trace','trace.npz'),('pose','N415-body.npz'),('exposure','N415-rgb.npz'),
                     ('samples','N415-samples.json'),('result','N415.json')]:
        path,=dest.rglob(name)
        check(digest(path)==expected[key],'wrong output '+key)
    return dict(case=CASE,offline=True,receipt_sha256=ACCEPT,digests=expected,
                score={k:row[k] for k in ['strict','steps','signed','home_mm','gap_mm','overlap_ms','before_entry']})

def test(case,base,out,expected,omit=None):
    proc=launch(base,out,omit)
    print(case,proc.returncode,flush=True)
    if expected:
        check(proc.returncode!=0 and expected in proc.stderr.decode() and not list(out.rglob('验收.json')),
              'wrong failure for '+case+' '+proc.stderr.decode()[-280:].replace(str(ROOT),'[repo]'))
        result=dict(missing=expected)
    else:
        check(proc.returncode==0,'unexpected failure '+proc.stderr.decode()[-400:].replace(str(ROOT),'[repo]'))
        result=receipt(out)
    return dict(test=case,exit_code=proc.returncode,**result)

def replay(source,kit,output):
    check(not output.exists() and not output.is_symlink() and output.parent.resolve()==output.absolute().parent,'new output required')
    rows=load_inputs(kit)
    cases=[]
    with TemporaryDirectory(dir=output.parent) as raw:
        temp=Path(raw)
        root=temp/'project'
        root.mkdir()
        copy_archive(source,root,rows)
        cases.append(test('archive',root,temp/'a',"No module named 's2r_blind'"))
        supplement(kit,root,rows)
        check({str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}=={r['path'] for r in rows},'not isolated')
        for key,basename in [('urdf','p30w_c0_hw0d3.urdf'),('policy','policy.onnx')]:
            original,=root.rglob(basename)
            original.rename(temp/basename)
            try:cases.append(test(key,root,temp/key,basename))
            finally:(temp/basename).rename(original)
        cases.append(test('agent',root,temp/'agent',"No module named 'langgraph'",AGENT))
        cases.append(test('onnx',root,temp/'onnx',"No module named 'onnxruntime'",ISAAC/'onnxruntime'))
        cases.append(test('ready',root,temp/'full',None))
    with output.open('x') as f:print(json.dumps(cases,indent=2,ensure_ascii=False),file=f)

if __name__=='__main__':
    os.umask(0o077)
    replay(*map(lambda s:Path(s).absolute(),sys.argv[1:]))

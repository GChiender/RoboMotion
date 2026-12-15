"""Offline, disposable Python rebuild in a restricted network and mount namespace."""
import csv,hashlib,json,os,subprocess,sys
from pathlib import Path

WORK=Path(__file__).resolve().parents[3]
BASE=Path.home()/'miniconda3'
PROJECT=(Path.home() / 'Workspace/RoboDog')
PREVIOUS=WORK/'unit_tests/task_p30w_s2r_watch/pack/正式'

def check(ok,reason):
    if not ok:
        raise ValueError(reason)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def emit(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def command(mounts,env):
    cmd=['/usr/bin/bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv',
         '--proc','/proc','--dev','/dev','--tmpfs','/tmp','--tmpfs','/run',
         '--ro-bind','/usr','/usr','--symlink','usr/bin','/bin',
         '--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64']
    for path in ('/etc/ld.so.cache','/sys/devices/system/cpu'):
        cmd+=['--ro-bind',path,path]
    for mode,src,dest in mounts:
        cmd+=[mode,str(src),str(dest)]
    default=dict(PATH='/opt/p30/bin:/usr/bin:/bin',HOME='/tmp',PYTHONNOUSERSITE='1',
                 PYTHONDONTWRITEBYTECODE='1',LC_ALL='C.UTF-8',OPENBLAS_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                 LANGSMITH_TRACING='false',LANGCHAIN_TRACING_V2='false',PIP_CONFIG_FILE='/dev/null',
                 PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_NO_INDEX='1',PIP_NO_CACHE_DIR='1')
    for key,val in (default|env).items():
        cmd+=['--setenv',key,str(val)]
    return cmd

def execute(cmd):
    return subprocess.run(cmd,env={'PATH':'/usr/bin:/bin'},capture_output=True,timeout=210)

def run(cmd):
    res=execute(cmd)
    if res.returncode:
        raise ValueError('subprocess failed '+(res.stdout.decode()[-330:]+res.stderr.decode()[-580:]).replace(str(Path.home()),'$HOME'))
    return res.stdout.decode()

def build_python(kit,blank):
    blank.mkdir(mode=0o700)
    mounts=[('--ro-bind',BASE/sub,BASE/sub) for sub in ('bin','lib','libexec','condabin','conda-meta','share')]
    mounts+= [('--ro-bind',kit/'conda','/archives'),('--bind',blank,'/opt/p30')]
    settings=dict(CONDA_PKGS_DIRS='/tmp/pkgs',CONDA_OFFLINE='true',CONDARC='/dev/null',
        CONDA_NO_PLUGINS='true',CONDA_CREATE_DEFAULT_PACKAGES='',CONDA_SOLVER='classic',
        CONDA_DEFAULT_THREADS='1',CONDA_EXECUTE_THREADS='1',CONDA_VERIFY_THREADS='1',CONDA_EXTRACT_THREADS='1')
    cmd=command(mounts,settings)+['--chdir','/tmp',str(BASE/'bin/conda'),'create','-p','/opt/p30','-y',
         '--offline','--no-deps','--copy','--no-default-packages','--file','/archives/explicit.txt']
    run(cmd)
    print('offline CPython created',flush=True)

if __name__=='__main__':
    build_python(*map(Path,sys.argv[1:]))

def install(kit,blank):
    cmd=command([('--ro-bind',kit/'wheels','/wheels'),('--bind',blank,'/opt/p30')],{})
    pip=cmd+['--chdir','/tmp','/opt/p30/bin/python','-IB','-m','pip','--isolated','--disable-pip-version-check','--no-cache-dir']
    status=run(pip+['install','--no-index','--no-compile','--no-deps','--require-hashes',
                    '--only-binary=:all:','--find-links=/wheels','-r','/wheels/requirements.txt'])
    print('installed',len(status.splitlines()),flush=True)
    print(run(pip+['check']).strip(),flush=True)
    return json.loads(run(pip+['list','--format=json']))

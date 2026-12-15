"""Trace successful file opens from a single offline blind-patrol task."""
from pathlib import Path
import codecs,collections,importlib.util,os,re,subprocess,sys
from s2r_horizon.portable import AGENT,ROOT,SCENE,ISAAC,RUNTIME,require,relative,sha,read,sandbox
from s2r_horizon.portable_inventory import BOARD,HISTORY,ENGINE
WORK=Path(__file__).resolve().parents[3]
BASE=Path('unit_tests/task_p30w_s2r_blind/main')
TASK=Path('unit_tests/task_p30w_s2r_watch/pack')
CASE=('bay','N415','early','lookout')
DB_PIN='cb0225073a37f5432b622b65e13eb50b39f8634ff052642f5192a655dcca227c'

def is_source(name):
    try:
        p=relative(name)
    except ValueError:
        return False
    return p.parts[:2] in [('Tools','p30w_motion'),('unit_tests','task_p30w_auto_actions'),
                          ('unit_tests','task_p30w_sim_real')] and p.suffix=='.py'

def command(base,out,scan=False):
    cmd=sandbox(base,out)[:-5]
    if scan:
        for name in ['Tools/p30w_motion','unit_tests']:
            (base/name).mkdir(parents=True,exist_ok=True)
            cmd.extend(['--ro-bind',str(WORK/name),str(ROOT/name)])
        for name in [BOARD,HISTORY,SCENE/'视觉',SCENE/'备份/全场母源.npz',
                     *(Path('Tools/patrol_agent')/f for f in ENGINE)]:
            if (ROOT/name).is_dir():
                (base/name).mkdir(parents=True,exist_ok=True)
            else:
                (base/name).parent.mkdir(parents=True,exist_ok=True)
                (base/name).touch()
            cmd.extend(['--ro-bind',str(ROOT/name),str(ROOT/name)])
        cmd+=['/usr/bin/strace','-ff','-s','4096','-e','trace=openat,open','-o','/run/result/access']
    return cmd+[str(RUNTIME/'bin/python'),'-Bu','-m','s2r_blind.replay',*CASE]

def execute(base,out,scan=False):
    out.mkdir(mode=0o700)
    proc=subprocess.run(command(base,out,scan),capture_output=True,timeout=180,env={'PATH':'/usr/bin:/bin'})
    return proc

def trace(folder):
    folder.mkdir(mode=0o700)
    base=folder/'empty'
    base.mkdir()
    proc=execute(base,folder/'out',True)
    if proc.returncode:
        print(proc.stderr.decode()[-1200:].replace(str(ROOT),'[repo]'))
        raise SystemExit(proc.returncode)
    print(proc.stdout.decode().splitlines()[-1])

if __name__=='__main__':
    os.umask(0o077)
    trace(Path(sys.argv[1]))

def successful(folder):
    opened=set()
    for trace_file in folder.glob('access.*'):
        with trace_file.open(encoding='utf-8') as f:
            for line in f:
                if 'O_RDONLY' not in line or 'O_DIRECTORY' in line or not re.search(r' = [0-9]+$',line):
                    continue
                token=re.search(r'"((?:[^"\\]|\\.)*)"',line)
                if not token:
                    continue
                name=codecs.escape_decode(token[1].encode())[0].decode()
                p=Path(name)
                if not p.is_absolute():
                    if p.parts[0] not in ("Tools","unit_tests","实验"):
                        continue
                    p=ROOT/p
                if p.is_relative_to(ROOT) and not p.is_relative_to(ROOT/AGENT) and p.suffix=='.pyc':
                    p=Path(importlib.util.source_from_cache(p))
                opened.add(p)
    return sorted(opened)

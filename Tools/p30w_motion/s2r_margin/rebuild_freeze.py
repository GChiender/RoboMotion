"""Resolve local-only dependency closure within a temporary read-only namespace."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil,sys,tarfile

BASE='a5802e81955a16825091abafa2a5de67bfdda6eccce1bb4865b32430e279e9b7'
PROBE="""
import sys,json,os
needed=set()
def trace(event,args):
 if event=='open' and isinstance(args[0],str):
  path=os.path.abspath(args[0])
  if path.startswith(os.getcwd()+'/') and os.path.isfile(path):
   needed.add(os.path.relpath(path))
sys.addaudithook(trace)
from s2r_contactfit import settle
e=settle.world()
print(e.actor.driver.walk.names)
with open('/run/result/paths.json','x')as f:json.dump(sorted(needed),f,ensure_ascii=False)
"""


def discover(prior,dest):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import rebuild_lib as lib
    p=lib.helper(prior)
    catalog=p.pinned(prior,Path('inputs.json'),BASE)
    with TemporaryDirectory(dir=dest.parent) as td:
        root=Path(td)/'probe'
        output=Path(td)/'result'
        root.mkdir()
        output.mkdir()
        p.supplement(prior,catalog,root)
        for mod in Path('Tools/p30w_motion').glob('s2r*/*.py'):
            if (root/mod).exists() or mod.parent.name=='s2r_margin':continue
            if mod.resolve()!=mod.absolute() or not p.safe_text(mod.read_bytes()):continue
            (root/mod).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(mod,root/mod)
        bridge=Path("unit_tests/task_p30w_sim_real/policy/cutoff_audit.py")
        p.require(bridge.resolve()==bridge.absolute() and p.safe_text(bridge.read_bytes()),"unsafe bridge")
        (root/bridge).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(bridge,root/bridge)
        proc=lib.launch(p,root,output,PROBE)
        print(proc.stdout.decode(),proc.stderr.decode()[-1200:])
        if proc.returncode:sys.exit(proc.returncode)
        files=[f for f in p.read(output/"paths.json") if not f.startswith("Tools/patrol_agent/.venv/")]
        sources={r['path']:r['kind'] for r in catalog['rows']}
        rows=[]
        for f in files:
            name=root/p.relative(f)
            typ=sources.get(f,'project')
            p.require(f.endswith('.py') or typ in ('calibration','board'),'unexpected asset')
            p.require(name.resolve()==name and name.stat().st_size<p.LIMIT
                      and p.safe_text(name.read_bytes()),'source '+f)
            rows.append(dict(p.record(name,f),kind=typ))
        p.require(str(bridge) in files and len(files)==263,'changed discovery')
        dest.mkdir()
        with tarfile.open(dest/'supplement.tar','x') as arc:
            for r in rows:
                entry=tarfile.TarInfo(r['path'])
                entry.size=r['bytes']
                entry.mode=0o400
                with (root/r['path']).open('rb') as src:arc.addfile(entry,src)
        shutil.copyfile(prior/'portable.py',dest/'portable.py')
        p.write(dest/'inputs.json',dict(rows=rows,supplement_sha256=p.sha(dest/'supplement.tar')))
        print('dependencies',len(files),p.sha(dest/'inputs.json'),p.sha(dest/'supplement.tar'))


if __name__=='__main__':discover(*(Path(x).absolute() for x in sys.argv[1:]))

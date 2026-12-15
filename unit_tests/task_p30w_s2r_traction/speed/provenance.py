import json,sys,numpy,mujoco,hashlib
from pathlib import Path
out,base,raw,prev,lng,pol,jsp,speed=map(Path,sys.argv[1:])
files=sorted(speed.glob('speed*.py'))+sorted(jsp.glob('*.py'))+[jsp/'plan.md']
for name in ['dynamics','s2r_contact/body','s2r_contact/transfer','s2r_contact/selection','s2r_contact/base_motion','s2r_contact/history','s2r_contact/policy_closed','s2r_rgb/inputs','s2r_rgb/contact','s2r_transfer/gravity','s2r_transfer/timed','s2r_cycle/reclock','s2r/native']:
 files.append(speed.parent/(name+'.py'))
sources=[raw,lng/'转向输入/inputs.json',lng/'平动初值/plan.json',lng/'短程对照/plan.json',pol/'freeze.json',pol/'physical.json',pol/'g1_hold.npz',pol/'g2_hold.npz',pol.parent/'轮地复核01/static_frozen.json']
for n,z in json.loads(sources[1].read_text())['data'].items():
 sources += [lng/'转向输入'/z['file'],lng/'平动初值'/(n+'.npz'),lng/'短程对照'/(n+'_zero_fit1.npz')]
 if z['index']<0:
  p=prev/z['source'];sources.extend([p,p.with_suffix('.json')])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
bundle=dict(python=sys.version.split()[0],numpy=numpy.__version__,mujoco=mujoco.__version__,policy_version=json.loads((pol/'freeze.json').read_text())['version'],urdf=json.loads(sources[1].read_text())['urdf'],
  worktree={str(p):digest(p) for p in files},project={str(p.relative_to(base)):digest(p) for p in sources},
  numerical_audit=json.loads((jsp/'audit.log').read_text().split('\n',2)[2]))
with (out/'来源.json').open('x') as f:json.dump(bundle,f,ensure_ascii=False,indent=2)
print(len(files),len(sources),bundle['numerical_audit'])

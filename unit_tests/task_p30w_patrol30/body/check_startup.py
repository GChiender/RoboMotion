from pathlib import Path
import sys,json,numpy as np
from patrol30.body import install,PatrolModes,step
from patrol30.scenes import scenes
root=Path(sys.argv[1]); results=[]
for scene in scenes():
    w,xml=install(scene)
    w.actor=PatrolModes(w)
    seen=[]
    for i in range(90):
        _,hit=step(w,[0.,0.,0.])
        assert hit is None
        d=w.data
        seen.append(np.r_[d.qpos[:7],d.qvel[:6],d.qpos[w.qi],d.qvel[w.vi]])
    v=np.asarray(seen)
    with np.load(root/(scene['id']+'.npz')) as f:
        np.testing.assert_allclose(v[80:90],f['plant'][:10],rtol=0,atol=1e-11)
    speed=np.linalg.norm(v[-25:,7:9],axis=1).max()
    yaw=abs(v[-25:,12]).max()
    results.append(dict(id=scene['id'],peak_speed=speed,peak_rate=yaw,passed=bool(speed<=.01 and yaw<=.05)))
print('startup via independent rerun',len(results),sum(x['passed'] for x in results),max(x['peak_speed'] for x in results),max(x['peak_rate'] for x in results))
with Path(__file__).with_name('coupled_startup.json').open('x') as f:json.dump(results,f,indent=2)

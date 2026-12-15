from s2r_reserve import fast_pair as ref
from s2r_rate import gpu
from unittest.mock import patch
import torch
import traceback
ref.camera.offline()
net,warm,meta=ref.camera.setup(ref.VISION)
torch.manual_seed(929)
for sub in (net.main,net.aux):
 for u in sub.mod.graph.nodes:
    if getattr(getattr(u.target,'_schema',None),'is_mutable',False) and 'fill_' not in str(u.target):
        print('mut',u.name,u.target,u.args,str(u.kwargs)[:80])
 try:
    with patch.object(gpu,'specialize',lambda m,_:m):
        candidate,bench=gpu.capture(sub,True)
 except Exception:
    traceback.print_exc()

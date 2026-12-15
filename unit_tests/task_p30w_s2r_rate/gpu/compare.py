from s2r_reserve import fast_pair as ref
from s2r_rate.gpu import capture
import torch
import traceback
ref.camera.offline()
net,warm,meta=ref.camera.setup(ref.VISION)
torch.manual_seed(929)
for sub in (net.main,net.aux):
 for fuse in (True,False):
    try:
        candidate,bench=capture(sub,fuse)
    except Exception:
        traceback.print_exc()

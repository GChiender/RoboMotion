"""Same pair; release crops when the primary outputs are ready on the host."""
from pathlib import Path
from unittest.mock import patch
from threading import Event
import json,sys
from . import speed_run
from .speed_barrier import wait_if_crop

def run(dest):
    original=speed_run.candidate
    def held(net,pair,*args):
        import overlap9 as v
        batch,decode_cpu=net.batch,v.decode_cpu
        signal=Event()
        def ready(*a):
            signal.set()
            return decode_cpu(*a)
        def staged(images,module):
            wait_if_crop(module,net.aux,signal)
            return batch(images,module)
        with patch.object(net,'batch',staged),patch.object(v,'decode_cpu',ready):
            return original(net,pair,*args)
    with patch.object(speed_run,'candidate',held):
        speed_run.run(dest)
    with (dest/'附加.json').open('x') as fd:
        json.dump({k:speed_run.ref.digest(Path(__file__).with_name(k)) for k in
                   ['speed_hold.py','speed_barrier.py']},fd,indent=2)

if __name__=='__main__':run(Path(sys.argv[1]))

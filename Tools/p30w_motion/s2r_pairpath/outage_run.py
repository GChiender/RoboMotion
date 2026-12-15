"""Keep the parent arm and its time gates intact."""
from pathlib import Path
import sys
from .outage import entry

def execute(root,profile,site):
    from s2r_camloop import run
    tag=entry(profile,site)
    if tag=='edge10':run.run(root,tag,site)
    elif tag=='freeze':
        from .outage_freeze import frozen
        with frozen():run.run(root,tag,site)
    else:
        from .outage_clock import instrument
        with instrument(tag):run.run(root,tag,site)
    print('DONE outage',profile,site,flush=True)

if __name__=='__main__':execute(Path(sys.argv[1]).resolve(),*sys.argv[2:])

"""Use independent extended column scoring only on the corresponding detector."""
import sys
from pathlib import Path
from .light import single
from .testview import verify_mode
if __name__=='__main__':
    _,root,k,s=sys.argv
    with verify_mode(k):single(Path(root),k,s)

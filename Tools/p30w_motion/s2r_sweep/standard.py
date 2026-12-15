"""An empty world has no entry records. Validate it but never synthesize a dummy event."""
from pathlib import Path
import sys
from unittest.mock import patch
from s2r_passage import pipeline
from . import audit
from .study import require


def checked(out,name,rows):
    if name=='入区':require(len(rows)==0,'unexpected person')
    else:audit.save(out,name,rows)


if __name__=='__main__':
    with patch.object(pipeline,'save',checked):
        audit.run(Path(sys.argv[1]),Path(sys.argv[2]),False,int(sys.argv[3]))

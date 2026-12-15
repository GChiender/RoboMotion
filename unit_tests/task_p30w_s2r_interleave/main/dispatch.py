"""Fresh joint test against the pilot V702 receipt, pending full-batch audit."""
from s2r_interleave import queue as q
import json,sys
from pathlib import Path
from unittest.mock import patch
with patch.dict(q.PROFILES,overlap15=('先导检查15','实跑15','run','overlap15')):
    sys.argv=['agent','dispatch',str(q.HERE/'派单'), 'V702=overlap15','V720=overlap10','V703=overlap15']
    q.main()

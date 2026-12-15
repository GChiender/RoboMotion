"""Continue only from the exact database and prior receipt checked by reentry.after."""
import sys
from pathlib import Path
from unittest.mock import patch
from s2r_reentry import recover
from s2r_still.recover import before,HERE,require,sha
from s2r_still.context import load
base=Path(sys.argv[2])
require(base.resolve()==base and sha(base/'巡检.sqlite3')==recover.DATABASE and
        load(base/'上版.json')==load(recover.parent.HERE/'回读.json'),'resume point')
with patch.object(recover,'restore',lambda root:recover.after(root,base)):
    before(Path(sys.argv[1]),HERE/'上版回读')

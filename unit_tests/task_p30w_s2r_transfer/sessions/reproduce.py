"""Run the production extractor again in memory; require byte-for-byte NPZ agreement."""
import hashlib
import io
import json
import sys
from pathlib import Path
import numpy as np
from s2r_transfer import sessions as s

out=Path(sys.argv[1])
original=json.loads((out/'sessions.json').read_bytes())
for key in s.CASES:
    data,meta=s.extract(key)
    r=original['cases'][key]
    s.require(all(r[k]==v for k,v in meta.items()),'manifest')
    buffer=io.BytesIO()
    np.savez_compressed(buffer,**data)
    sha=hashlib.sha256(buffer.getbuffer()).hexdigest()
    s.require(sha==s.sha(out/(key+'.npz'))==r['sha256'],'new bytes')
    print(key,sha)

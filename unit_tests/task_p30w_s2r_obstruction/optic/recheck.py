"""Replay all three frozen optical panels. Compare each table and source anchor bytewise."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from s2r_obstruction.optic_run import run
from gain_trial import run as opt
from posture_trial import run as rigid

here = Path(__file__).resolve().parent
with TemporaryDirectory(dir=here) as d:
    root = Path(d)
    run(root/'panel')
    opt(root/'panel',root/'gain')
    rigid(root/'pose',here/'正式')
    generated = sorted(root.glob('*/*'))
    if len(generated)!=11:
        raise ValueError('unexpected table count')
    for f in generated:
        expected = (here/'正式'/f.name).read_bytes()
        if f.read_bytes()!=expected:
            raise ValueError(f.name)
        print('matched',f.name,sha256(expected).hexdigest())

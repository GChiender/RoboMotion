"""Independent board-time replay and table verification."""
from pathlib import Path
import tempfile
import csv
import sys
import numpy as np
from s2r_cycle.transfer import run

source, frozen, out = map(Path, sys.argv[1:])
with tempfile.TemporaryDirectory() as folder:
    target = Path(folder)/'export'
    run(source, frozen, target)
    with (target/'旧场逐轴.csv').open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 16*2*2*3
    for path in target.glob('*.npz'):
        with np.load(path) as arrays, np.load(source/path.name) as native:
            idx = native['send_ns'].searchsorted(arrays['board_ns'])
            np.testing.assert_array_equal(native['send_ns'][idx], arrays['board_ns'])
            for j, axis in enumerate(native['joint_names']):
                field = 'dq' if axis.endswith('_foot_joint') else 'q'
                np.testing.assert_array_equal(arrays['measured'][:,j],native[field][idx,j])
                for row in rows:
                    if row['试次'] != path.stem or row['轴'] != axis or row['窗口'] != '含尾窗':
                        continue
                    err = arrays[row['模型']][:,j] - native[field][idx,j]
                    np.testing.assert_allclose(float(row['RMSE']),np.linalg.norm(err)/len(err)**.5,atol=1e-12,rtol=0)
        print(path.name, 'native times and all 16 axes checked')
    for f in target.iterdir():
        if f.read_bytes() != (out/f.name).read_bytes():
            raise ValueError(f'different {f.name}')
        print('byte-identical', f.name)

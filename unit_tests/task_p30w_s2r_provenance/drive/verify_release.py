"""Verify a reissued archive against the immutable local prior release."""
from pathlib import Path
import sys
from zipfile import ZipFile
import hashlib
import numpy as np
from s2r_provenance.drive_run import c, load_speed


def equal_tables(old, new, stage):
    folder = new / stage
    prior = c.read(old/stage/'轨迹.csv')
    items = c.read(folder/'轨迹.csv')
    for a, b in zip(prior, items, strict=True):
        speed = b['segment']+'_speed'
        assert a.pop('estimates') == c.sha(old/stage/(speed+'.npy'))
        assert b.pop('estimates') == c.sha(folder/(speed+'.npz'))
        assert a == b and b['sha256'] == c.sha(folder/b['file'])
    assert c.sha(old/stage/'指标.csv') == c.sha(folder/'指标.csv')


def verify(old, new):
    if not __debug__:
        raise RuntimeError('assertions required')
    digest = c.sha(old/'SHA256SUMS')
    assert digest == 'aa5f972f1daf92c77c096e224659fae750a87db95cd8d924d586ec96df69763a'
    for line in (old/'SHA256SUMS').read_text().splitlines():
        value, name = line.split('  ',1)
        assert value == c.sha(old/name)
    assert not [p for p in new.rglob('*') if p.is_file() and p.name!='SHA256SUMS'
                and p.suffix not in ('.npz','.json','.csv','.jsonl','.txt','.md','.png')]
    assert len(list(new.rglob('*.npz'))) == 32
    for before in old.rglob('*.npy'):
        after = new/before.relative_to(old).with_suffix('.npz')
        with ZipFile(after) as z:
            assert hashlib.sha256(z.read('speed.npy')).hexdigest() == c.sha(before)
        np.testing.assert_array_equal(np.load(before,allow_pickle=False), load_speed(after))
    for before in old.rglob('*.npz'):
        assert c.sha(before) == c.sha(new/before.relative_to(old))
    for phase in (Path('.'), Path('一致性')):
        prior, folder = old/phase, new/phase
        for stage in ('开发','复验'):
            equal_tables(prior, folder, stage)
        for file in ('冻结.json','复验.json'):
            assert c.load(prior/file)['scores'] == c.load(folder/file)['scores']
        assert c.load(folder/'复验.json')['lock'] == c.sha(folder/'冻结.json')
        lock = c.load(folder/'冻结.json')
        for key, value in lock['dev'].items():
            assert c.sha(folder/'开发'/key) == value
        for key, value in lock['config']['code'].items():
            assert c.sha(c.ROOT/key) == value
    for before in old.glob('*.csv'):
        assert c.sha(before) == c.sha(new/before.name)
    for path in (old,new):
        meta = c.load(path/'模型依据.json')
        key = meta.pop('scoring_code')
        if path == old:
            assert key == c.sha(Path(__file__).parent/'旧版脚本/drive_score.py')
            history = meta
        else:
            assert key == c.sha(c.ROOT/'Tools/p30w_motion/s2r_provenance/drive_score.py')
            assert history == meta
    assert c.sha(old/'复算.sh') == c.sha(new/'复算.txt')
    assert c.sha(old/'截断复算.txt') == c.sha(new/'截断复算.txt')
    print('旧版清单校验通过', digest)
    print('16 份初速数据解包后的字节完全一致，16 份仿真轨迹文件散列完全一致。')
    print('两轮开发与复核评分、方向和逐轴差值、最差轨迹表、截断预测校验结果均一致。')
    print('新容器及索引、脚本、冻结清单引用通过核验。')


if __name__ == '__main__':
    verify(Path(__file__).parent/'原始版本', Path(sys.argv[1]))

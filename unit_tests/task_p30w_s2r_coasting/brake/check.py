"""Independent artifact and raw-channel cross-check, including clock support and holdout split."""
import csv,hashlib,json,sys
from pathlib import Path
from itertools import combinations
import numpy as np

def verify(path):
    def read(name):
        with (path/name).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
    receipt=json.loads((path/'回执.json').read_text())
    snapshot=receipt['files']
    assert set(snapshot)=={p.name for p in path.iterdir() if p.suffix in ('.csv','.npz','.json') and p.name!='回执.json'}
    for k,v in snapshot.items():assert hashlib.sha256((path/k).read_bytes()).hexdigest()==v,k
    scores=read('排序.csv')
    freeze=json.loads((path/'冻结.json').read_text())
    assert freeze['slot']==int(min(scores[1:],key=lambda r:float(r['relative']))['slot'])==1
    assert len(scores)==7 and len(read('开发.csv'))==4*7*7
    assert set(r['series'] for r in read('开发.csv'))==set(freeze['dev'])
    windows=read('逐窗.csv')
    assert len(windows)==168 and len(read('末段.csv'))==24
    assert {r['event'] for r in windows if r['phase']=='settle' and r['status']!='ok'}=={'D1L','D2L'}
    for k in freeze['dev']+freeze['check']:
        with np.load(path/(k+'_0_0.npz')) as original:
            for p in path.glob(k+'_?_?.npz'):
                with np.load(p) as z:
                    assert not np.any(z['work_J']>0)
                    assert np.all(np.diff(z['t'])==20_000_000)
                    idx=int(p.stem[-1])
                    if idx:
                        sel=z['t']<z['switch'][idx-1]
                        assert not np.any(z['work_J'][z['t'] + 20_000_000 <= z['switch'][idx-1]])
                        for name in ('x','vxy','loads_N','contact_sq_N_m2s2'):
                            np.testing.assert_array_equal(z[name][sel],original[name][sel])
    assert len(list(path.glob('*_?_?.npz')))==40
    rows=read('轮缘与力矩.csv')
    for p in path.glob('*_probe.npz'):
        event=p.stem.split('_')[0]
        with np.load(p) as z:
            x=z['mid']
            errors=[]
            for group in combinations(range(4),3):
                y=x[:,group]
                errors.append((np.sum((y-y.mean(axis=1,keepdims=True))**2,axis=2)).mean(axis=1))
            np.testing.assert_allclose(z['now_r3']**2,np.min(errors,axis=0),atol=1e-14)
            use=(z['jt']>z['at'])&(z['jt']<=z['at']+300_000_000)
            u=z['mit'][z['mt'].searchsorted(z['jt'][use],'right')-1][:,-4:]
            assert np.all(u[:,:,4]==5) and not np.any(u[:,:,[1,3]])
            np.testing.assert_array_equal(z['pd'][use],u[:,:,2]-5*z['v'][use,-4:])
            row,=[r for r in rows if r['event']==event and r['phase']=='first']
            assert int(row['wheels'])==600 and int(row['count'])==60
    print('verified',len(snapshot),'files and 40 integrations')
if __name__=='__main__':verify(Path(sys.argv[1]))

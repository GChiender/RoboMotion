import hashlib,io,json,zipfile
import numpy as np
from pathlib import Path
include=['复测结论.txt','联采核验.json','时延核验.json','双相机核验.json','既有150秒/双相机核验.json','对齐/*.npz','对齐/核验.json','对齐/质量标记.json','运动筛查/P30W_motion_13029.npz','运动筛查/使用说明.txt','运动筛查/筛查统计.json','运动筛查/筛查索引.tsv','通信/异常帧*.json','通信/异常帧核验.txt','既有150秒/通信/异常帧*.json','既有150秒/通信/异常帧核验.txt']
files=sorted({f for pattern in include for f in Path('.').glob(pattern)})
name=Path('P30W_离线数据与诊断.zip')
digest=lambda blob:hashlib.sha256(blob).hexdigest()
with zipfile.ZipFile(name,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for f in files:z.write(f)
    z.writestr('SHA256SUMS',''.join(f'{digest(f.read_bytes())}  {f}\n' for f in files))
with zipfile.ZipFile(name) as z:
    assert z.testzip() is None
    for f in files: assert z.read(str(f))==f.read_bytes()
    def load(s): return np.load(io.BytesIO(z.read(s+'.npz')),allow_pickle=False)
    stats=json.loads(z.read('对齐/质量标记.json'))
    for key in ('复采','既有150秒'):
        with load('对齐/'+key) as n,load('对齐/'+key+'_mask') as m:
            assert np.array_equal(n['send_ns'],m['send_ns'])
            assert n['q'].shape==(stats[key]['rows'],16)
            assert m['keep'].sum()==stats[key]['keep']
            assert not (m['keep'] & ~n['all_valid']).any()
            print(key,n['q'].shape,m['keep'].sum())
    with load('运动筛查/P30W_motion_13029') as m:
        assert (np.diff(m['send_ns'])>0).all() and m['q'].shape==(13029,16)
        print('运动片段',m['q'].shape, (m['send_ns'][-1]-m['send_ns'][0])/1e9)
    print('files',len(files),name.stat().st_size)
Path('SHA256SUMS').write_text(f'{digest(name.read_bytes())}  {name}\n')

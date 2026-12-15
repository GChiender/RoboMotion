"""Independent clock-domain and prefix checks on archived predictions."""
from s2r_handoff.wheel_run import *
from itertools import product
from collections import defaultdict

def task(job):
    inputs,folder,row=job
    raw,b=s.state.source(inputs,row['source'])
    path=folder/row['file']
    assert sha(path)==row['sha256']
    with np.load(path)as fp:z=dict(fp)
    order=[list(raw['joint_names']).index(k)for k in z['axes']]
    resets=[s.Reset()for _ in range(3)]
    count=0
    for j in reversed(range(len(z['start']))):
        at=int(z['start'][j])
        prefix={}
        for key in ['state','cmd','target','imu']:
            t=key+'_board_ns'
            cut=raw[t]<at
            prefix[t]=raw[t][cut].copy()
            prefix[key]=raw[key][cut].copy()
        action=closed(prefix,at,int(b['edges'][0,0]),order,int(b['board'].searchsorted(at)),resets,int(z['lag_ticks']))
        for key,val in action.items():np.testing.assert_array_equal(val,z[key][j])
        actual=raw['state'][raw['state_board_ns'].searchsorted(at+H*STEP,'right')-1][:,order,:2]
        np.testing.assert_array_equal(z['truth'][j],actual)
        count+=12
    print(row['segment'],count,flush=True)
    return count

def audit(out):
    got=defaultdict(list)
    for stage in ['开发','复验']:
        for r in read(out/stage/'轨迹.csv'):
            with np.load(out/stage/r['file']) as z:
                y=z['velocity'];v=z['truth'][:,:,12:,1];age=z['age_hat']
                lag=int(z['lag_ticks'])
                assert lag==1
            # independent averaging using a direct convolution sum
            for a,b in product(range(4),repeat=2):
                if a!=b and a*b:continue
                for aged in (False,True):
                    if aged and (a!=b or a==3):continue
                    variant=TAPS[a]+'_'+TAPS[b]+('_age' if aged else '')
                    stamps=H[None,:]-(age[:,None] if aged else np.zeros((len(v),1),int))
                    taps=([1],[0,1],[.25,.5,.25],[1/32]+[1/16]*15+[1/32])[b]
                    pred=sum(c*np.take_along_axis(y[:,:,a],(stamps-i)[:,None,:,None],axis=2)
                             for i,c in enumerate(taps) if c)
                    got[r['source'],variant].append((pred-v[:,None])**2)
    scores={k:np.sqrt(np.concatenate(m).mean((0,3)))for k,m in got.items()}
    rows=read(out/'分组.csv')
    worst=0.
    for r in rows:
        expected=scores[r['source'],r['variant']][MODELS.index(r['model']),int(r['ms'])//20-1]
        worst=max(worst,abs(float(r['wheel'])-expected))
    print('score',len(rows),worst)
    assert worst<1e-11
if __name__=='__main__':
    *inputs,out=map(Path,sys.argv[1:])
    jobs=[(tuple(inputs),out/stage,row)for stage in ['开发','复验']for row in read(out/stage/'轨迹.csv')]
    with ProcessPoolExecutor(max_workers=3)as pool:
        assert sum(pool.map(task,jobs))==3960
    audit(out)

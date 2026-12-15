"""Future-stripped replays and independent cube identities."""
import itertools
from collections import defaultdict
from s2r_async.wheel_run import *
def task(job):
    inputs,folder,record=job
    n=record['source']
    raw,b=s.state.source(inputs,n)
    path=folder/record['file']
    assert sha(path)==record['sha256']
    with np.load(path) as f:x=dict(f)
    resets=[s.Reset()for _ in range(4)]
    for j in reversed(range(len(x['start']))):
        at=int(x['start'][j])
        pre={}
        for k in ('state','imu','target','cmd'):
            t=k+'_board_ns'
            a=raw[t]<at
            pre[k]=raw[k][a].copy()
            pre[t]=raw[t][a].copy()
        order=[list(raw['joint_names']).index(k)for k in x['axes']]
        _,_,modes=closed(pre,at,int(b['edges'][0,0]),order,int(b['board'].searchsorted(at)),resets)
        for q,index in enumerate((0,16,17,18)):
            np.testing.assert_array_equal(modes[q][0],x['sim'][j,index])
            np.testing.assert_array_equal(modes[q][1],x['mit'][j] if q==0 else x['other_mit'][j,q-1])
    print(path.name,len(x['start'])*4,'identical',flush=True)
    return len(x['start'])*4

def check(d):
    m=defaultdict(list)
    for sub in ['开发','复验']:
        for r in read(d/sub/'轨迹.csv'):
            with np.load(d/sub/r['file']) as f:
                e=(f['sim'][:,:,1:,38:42]-f['actual'][:,None,:,12:,1])**2
                m[r['source']].append(e)
    m={n:np.concatenate(xs).mean(0)for n,xs in m.items()}
    mx=0.
    rows=read(d/'分组.csv')
    for r in rows:
        v=m[r['source']][SPECS.index(r['model']),int(r['ms'])//20-1]
        mx=max(mx,abs(float(r['wheel'])-v.mean()**.5))
    n=0
    for r in read(d/'分解.csv'):
        if r['effect'] not in ('wheel','leg','delay','motor'):continue
        v=m[r['source']][:,int(r['ms'])//20-1]
        e=v.mean(1) if r['axis']=='all' else v[:,['FL','FR','RL','RR'].index(r['axis'][:2])]
        idx=['wheel','leg','delay','motor'].index(r['effect'])
        vv=[]
        for perm in itertools.permutations(range(4)):
            x=sum(1<<k for k in perm[:perm.index(idx)])
            vv.append(e[x]-e[x+(1<<idx)])
        mx=max(mx,abs(float(r['mse'])-np.mean(vv)))
        n+=1
    print('independent',len(rows),n,mx)
    assert mx<1.e-12
if __name__=='__main__':
    *inputs,dest=map(Path,sys.argv[1:])
    jobs=[(tuple(inputs),dest/sub,r)for sub in ('开发','复验') for r in read(dest/sub/'轨迹.csv')]
    with ProcessPoolExecutor(max_workers=3) as pool:
        assert sum(pool.map(task,jobs))==1320
    check(dest)

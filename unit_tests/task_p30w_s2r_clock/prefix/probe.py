"""Prefix-only model selection and one-step, teacher-fed target check.

No import of project selectors in the independent scorer. The last three calls
per source separately exercise the live selector on raw, cut, and poisoned data.
"""
from pathlib import Path
import hashlib,itertools,sys,csv,gzip,json
import numpy as np
from s2r_contact import policy_clock
from s2r_clock import select_frame as tested
from policy_input import Actor,ort

if not __debug__:raise RuntimeError('assertions required')
disk,dp,index,cd,logs=map(Path,sys.argv[1:])
here=Path(__file__).resolve().parent
policy_clock.WORK=here
out=disk/'前史'; dev=disk/'取帧'
ms=1000000
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def verify_grid():
    freeze=read(dev/'frozen.json')
    assert sha(dev/'搜索.csv')==freeze['grid'] and sha(dev/'plan.json')==freeze['plan']
    by={}
    for row in rows(dev/'搜索.csv'):
        ratio=int(row['active_hits'])/int(row['n'])
        assert ratio==float(row['ratio'])
        by.setdefault(int(row['guard']),{})[row['source']]=ratio
    assert set(by)==set(range(100,2001,50))
    assert all(set(v)=={'D1','CL2','CR1'} for v in by.values())
    obj={k:(min(v.values()),sum(v.values())/3) for k,v in by.items()}
    winners=sorted(k for k in obj if obj[k]==max(obj.values()))
    assert [winners]==freeze['ties']==[[750,800,850]]
    assert freeze['choice']==np.median(winners)
    return freeze['choice']
def source(n,record):
    if n.startswith('D'):
        assert sha(dp)==record['proof']['raw']==record['proof']['cmd']
        z=np.load(dp)
        r={k:z[k] for k in ('state','target','imu','state_board_ns','target_board_ns','imu_board_ns')}
        a,b=z['turn_command_board_ns'][0:2 if n=='D1' else 4][-2:]
        return r,z['cmd_board_ns'],z['cmd'],z['joint_names'],a[0],b[1]
    p=cd/read(index)['data'][n]['source']
    f=logs/p.stem/'data/arbitrated_se2.jsonl.gz'
    assert sha(p)==record['proof']['raw'] and sha(f)==record['proof']['cmd']
    z=np.load(p)
    with gzip.open(f) as stream:c=list(map(json.loads,stream))
    u=np.array([a['send_time_ns'] for a in c]); cmd=np.array([[a[k] for k in ('x','y','yaw')] for a in c])
    j=np.flatnonzero(cmd[:,2])
    r=dict(state_board_ns=z['send_ns'],target_board_ns=z['raw_target_send_ns'],imu_board_ns=z['raw_imu_send_ns'],
           state=np.stack((z['q'],z['dq']),axis=2),imu=z['raw_imu'],target=z['raw_target'])
    return r,u,cmd,z['joint_names'],u[j[0]],u[j[-1]+1]
def indices(r,t,skip,g=0):
    result=[]
    for key,s in zip(('state_board_ns','imu_board_ns'),skip):
        stamps=r[key];ids=np.searchsorted(stamps,t-g*1000)-1-s
        assert ids.min()>=0 and np.all(stamps[ids]<t-g*1000)
        result.append(ids)
    return result
def inference(r,changes,order,si,ii,walk,commands):
    actors=[Actor(stand=True,history_init='zero'),Actor(stand=False,history_init='zero')]
    data=[]
    for k,j in enumerate(changes):
        actor=actors[int(walk[k])]
        changed=k>0 and walk[k]!=walk[k-1]
        if changed:actor.reset()
        sel=order[:actor.size]
        prev=None if changed else actor.previous_action(r['target'][j-1,sel,:6])
        raw=r['imu'][ii[k]]
        a,b,c,d=raw[6:10]/np.linalg.norm(raw[6:10])
        down=[2*(d*b-a*c),-2*(b*c+a*d),2*(a*a+b*b)-1]
        x=r['state'][si[k],sel]
        packet=actor.step(raw[3:6],down,x[:,0],x[:,1],commands[k],previous=prev)
        if not walk[k]:packet=np.vstack([packet,np.tile([0.,0.,0.,0.,5.,60.],(4,1))])
        data.append(packet)
    return np.array(data)
def updates(r):
    x=r['target'][:,:,:2]
    return np.where((x[1:]!=x[:-1]).any((1,2)))[0]+1

pairs=list(itertools.product(range(2),repeat=2))
def derive(p,origin,order,g):
    ids=updates(p)[-12:];t=p['target_board_ns'][ids]
    assert len(t)==12 and (np.diff(ids)==10).all() and t.max()<origin
    assert (p['target'][ids,3::4,4]==5).all()
    hits=[]
    for skip in pairs:
        i,k=indices(p,t,skip)
        pred=inference(p,ids,order,i,k,[False]*12,np.zeros((12,3)))
        e=pred[5:,:12,0]-p['target'][ids[5:]][:,order[:12],0]
        hits.append(int((abs(e)<=1e-6).all(1).sum()))
    winner=np.argmax(hits).item() if max(hits)>=5 and hits.count(max(hits))==1 else None
    def timing(seq,skip,guard):
        si,ii=indices(p,seq,skip,guard)
        return [round(float(np.median(seq-p[key][ix]))/500000) for key,ix in zip(('state_board_ns','imu_board_ns'),(si,ii))]
    defaults=timing(t[-10:],(0,0),g)
    actual=defaults if winner is None else timing(t,pairs[winner],0)
    return hits,winner,defaults,actual

def main():
    print('CPU',sys.version.split()[0],np.__version__,ort.__version__,flush=True)
    guard=verify_grid()
    choices=read(out/'choices.json')
    assert sha(dev/'frozen.json')==choices['timing']
    assert sha(here.parent/'update/selection.md')==choices['plan']
    assert sha(Path(tested.__file__))==choices['code']
    records={r['source']:r for group in ('开发','复验') for r in read(disk/group/'sources.json')}
    total=np.array([0,0])
    for row in rows(out/'目标.csv'):
        n=row['source']; case=choices['cases'][n];record=records.pop(n)
        r,u,cmd,names,start,stop=source(n,record)
        order=np.array([list(names).index(j) for j in Actor().names])
        t0=start-200*ms
        end=min(stop+1500*ms,u[-1],r['imu_board_ns'][-1])
        t1=np.arange(t0,end,20*ms)[-1]
        assert t0==record['start']==case['origin'] and t1==record['end']
        past={};bad={}
        for key in ('imu','state','target'):
            k=key+'_board_ns';stamps=r[k]
            assert np.all(stamps[1:]>stamps[:-1])
            m=stamps<t0
            past[k],past[key]=stamps[m].copy(),r[key][m].copy()
            assert case['last_'+key]==int(past[k][-1])
            bad[k]=stamps.copy();bad[k][~m]=t0+np.arange((~m).sum())
            bad[key]=r[key].copy();bad[key][~m]=np.nan
        h,w,d,a=derive(past,t0,order,guard)
        assert h==[case[k] for k in ('h00','h01','h10','h11')] and w==case['pick']
        assert d==[case['default_state_half'],case['default_imu_half']] and a==[case['state_half'],case['imu_half']]
        b=dict(board=[t0],order=order.argsort())
        for data in (past,r,bad):
            assert tested.generate(data,b,guard)==case
        ids=updates(r); at=r['target_board_ns']
        ids=ids[(at[ids]>=t0)&(at[ids]<t1)]
        times=at[ids]
        si,ii=indices(r,times,(0,0),guard) if w is None else indices(r,times,pairs[w])
        target=r['target'][ids][:,order,:6]; walk=target[:,12,4]==3.
        z=out/row['file']
        assert sha(z)==row['sha256']
        z=np.load(z)
        for key,val in [('state_index',si),('imu_index',ii),('board',times),('reference',target),('walking',walk)]:
            assert np.array_equal(z[key],val),(n,key)
        ticks=np.arange(ids[0]-1500,ids[-1]+1,5)
        ui=u.searchsorted(at[ticks]-1450000)-1
        assert ui.min()>=0 and np.all(u[ui]<at[ticks]-1450000)
        shaped=policy_clock.smooth(cmd[ui])[(ids-ticks[0])//5]
        assert np.array_equal((shaped**2).sum(1)>.05,walk)
        pred=inference(r,ids,order,si,ii,walk,shaped)
        np.testing.assert_allclose(pred,z['predicted'],atol=1e-12,rtol=0)
        e=abs(pred-target)
        active=(e[:,:12,0]<=1e-6).all(1)&(e[:,12:,1]<=1e-5).all(1)
        packet=(e<=[1e-6,1e-5,1e-8,1e-8,1e-8,1e-8]).all((1,2))
        assert np.array_equal(z['match'],active)
        hit=int(active[walk].sum()); count=int(walk.sum())
        assert hit==int(row['active_hits']) and count==int(row['n']) and int(packet[walk].sum())==int(row['packet_hits'])
        total+=[hit,count]
        base=np.load(dev/(n+'_800.npz'))
        assert np.array_equal(base['board'],times) and np.array_equal(base['reference'],target)
        err=abs(base['predicted']-target)
        old=walk&(err[:,:12,0]<=1e-6).all(1)&(err[:,12:,1]<=1e-5).all(1)
        gained=int(sum(walk&active&~old)); lost=int(sum(walk&~active&old))
        print('800us vs chosen',int(old.sum()),hit,'gained',gained,'lost',lost)
        print(n,h,w,'age ms',np.array(a)*.5,hit,count,'after-cut poison, truncate, original identical',flush=True)
    assert not records
    print('total',*total,'missed',total[1]-total[0])
if __name__=='__main__':main()

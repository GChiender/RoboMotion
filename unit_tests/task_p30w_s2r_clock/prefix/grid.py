"""Compute all development grid scores from scratch, plus a prior-only negative control."""
from probe import *
from collections import Counter
def run():
    expected={(r['source'],int(r['guard'])):int(r['active_hits']) for r in rows(dev/'搜索.csv')}
    controls=0
    for group in ('开发','复验'):
        for record in read(disk/group/'sources.json'):
            n=record['source'];t0=record['start']
            r,u,cmd,names,start,stop=source(n,record)
            order=np.array([list(names).index(j) for j in Actor().names])
            ix=r['imu_board_ns']<t0
            neg={**r,'imu':r['imu'].copy()}
            neg['imu'][ix,3:6]+=1.
            choice=tested.generate(neg,dict(board=[t0],order=order.argsort()),800)
            print(n,'altered past gyro (+1 rad/s) selection',choice['pick'],flush=True)
            controls+=choice['pick']!=read(out/'choices.json')['cases'][n]['pick']
            if group!='开发':continue
            ids=updates(r);at=r['target_board_ns']
            ids=ids[(at[ids]>=t0)&(at[ids]<record['end'])]
            times=at[ids];target=r['target'][ids][:,order,:6];walk=target[:,12,4]==3.
            ticks=np.arange(ids[0]-1500,ids[-1]+1,5)
            ui=u.searchsorted(at[ticks]-1450000)-1
            shaped=policy_clock.smooth(cmd[ui])[(ids-ticks[0])//5]
            cache={}
            for g in range(100,2001,50):
                i,j=indices(r,times,(0,0),g)
                token=(i.tobytes(),j.tobytes())
                if token not in cache:
                    pred=inference(r,ids,order,i,j,walk,shaped)
                    e=abs(pred-target)
                    cache[token]=int(sum(walk&(e[:,:12,0]<=1e-6).all(1)&(e[:,12:,1]<=1e-5).all(1)))
                assert cache[token]==expected.pop((n,g))
            print(n,'39 settings, unique selections',len(cache),flush=True)
    assert not expected and controls>0
    print('117 training scores checked. Negative control changed',controls,'choices')
if __name__=='__main__':run()

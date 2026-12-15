from pathlib import Path
import sys,csv,json,hashlib
import numpy as np
from s2r_traction import steer
*inp,p=map(Path,sys.argv[1:])
tr=Path("Tools/p30w_motion/s2r_settle")
def read(f):
    with f.open(encoding='utf-8-sig') as g:return list(csv.DictReader(g))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
frozen=json.loads((p/'frozen.json').read_text())
assert frozen['search']==sha(p/'开发搜索.csv') and frozen['code']==sha(tr/'pair.py')
assert frozen['plan']==sha(Path(__file__).with_name('x').parent.parent/'feedback/plan.md')
train=['D1','CL2','CR1']; test=['D2','CL3','CR2']
assert frozen['dev']==train and frozen['review']==test
rows=read(p/'开发搜索.csv')
assert set(r['source'] for r in rows)==set(train)
assert set(r['source'] for r in read(p/'复验搜索.csv'))==set(test)
for family,lag in frozen['lag_ticks'].items():
    cost=[]
    for name in train:
        q=[r for r in rows if r['family']==family and r['source']==name and r['scale']=='20' and int(r['n'])>=100]
        if not q:continue
        x=np.array([np.mean([float(r['rmse'])**2 for r in q if int(r['lag'])==k]) for k in range(-10,11)])
        cost.append(x/x[10])
    if len(cost)!=3:
        assert family=="wheel" and lag==0
        continue
    assert int(np.argmin(np.mean(cost,axis=0)))-10==lag
print('fit frozen',frozen['lag_ticks'])
def rm(x):return np.sqrt((x*x).mean())
def ori(q):
    x,y,z,w=(q/np.linalg.norm(q,axis=1)[:,None]).T
    return np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))),np.c_[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]
def run():
    for folder,count in [('自由积分',30),('滚动对照',96)]:
        d=p/folder
        config=json.loads((d/'design.json').read_text())
        assert config['code']==sha(tr/('loop.py' if count==30 else 'roll.py'))
        if count==30:assert config['choice']==sha(p/'frozen.json')
        else:assert config['loop']==sha(tr/'loop.py')
        summary=read(d/'误差.csv');axis=read(d/'逐轴.csv');traces=read(d/'轨迹.csv')
        assert len(traces)==len({r['file'] for r in traces})==count
        assert len(axis)==16*len(summary)
        nrow=0;mx={};starts=[];collisions=0
        for name in train+test:
            raw,b,_,_=steer.read(*inp[:-1],name,False)
            t=b['board'];u=raw['imu_board_ns'];s=raw['state_board_ns'];c=raw['target_board_ns']
            st=raw['state'][np.searchsorted(s,t,'right')-1]
            iv=raw['imu'][np.searchsorted(u,t,'right')-1]
            y,up=ori(iv[:,6:10])
            interp=np.interp(t-t[0],u-t[0],ori(raw['imu'][:,6:10])[0])
            ranges={'whole':(0,len(t))}
            for k,(a,z) in enumerate(b['edges']):
                cap=b['edges'][k+1,0] if k+1<len(b['edges']) else t[-1]+1
                for suffix,lo,hi in [('onset',a,a+10**9),('steady',a+10**9,z-10**9),('release',z,min(cap,z+15*10**8))]:
                    ranges[suffix+str(k)]=np.searchsorted(t,[lo,hi])
            for r in traces:
                if name!=r['source']:continue
                f=d/r['file']
                assert sha(f)==r['sha256']
                with np.load(f) as z:v=dict(z)
                assert np.array_equal(v['board'],t)
                sim=v['sim'];names=list(raw['joint_names']);model=list(v['axis_names'])
                order=[model.index(j) for j in names]; np.testing.assert_array_equal(order,v['order'])
                back=[names.index(j) for j in model]
                if r['mode'].endswith('prior'):
                    last=[h[h<t[0]][-1] for h in [u,s,c]]
                    np.testing.assert_array_equal(last,v['last_input_ns']);starts.append(t[0]-last)
                    a=raw['state'][np.searchsorted(s,t[0])-1]
                    h=raw['imu'][np.searchsorted(u,t[0])-1]
                    np.testing.assert_allclose(sim[0,10:],np.r_[a[back,0],a[back,1]],atol=1e-12)
                    np.testing.assert_allclose(sim[0,7:10],h[3:6],atol=1e-12)
                    np.testing.assert_allclose(sim[0,[4,5,6,3]],h[6:10]/np.linalg.norm(h[6:10]),atol=1e-12)
                jv=np.array([j.endswith('foot_joint') for j in names]);za=np.arange(16)
                error=sim[:,10+np.array(order)+16*jv]-st[:,za,jv.astype(int)]
                gy=sim[:,7:10]-iv[:,3:6]
                yh,g=ori(sim[:,[4,5,6,3]])
                yaw=np.rad2deg(yh-yh[0]-interp+interp[0]);yp=np.rad2deg(yh-yh[0]-y+y[0])
                tilt=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(g,up),axis=1),(g*up).sum(1)))
                cmd=raw['target'][np.searchsorted(c,t[1:],'right')-1][:,back,:6]
                mt=v['mit'][np.searchsorted(v['ticks'],t[1:],'right')-1]-cmd
                for win,(i,j) in ranges.items():
                    sel=lambda x:x['source']==name and x['mode']==r['mode'] and x['window']==win
                    row,=[x for x in summary if sel(x)]
                    h=error[i:j];a=np.sqrt((h*h).mean(0));q=mt[max(i-1,0):j-1]
                    by={x['joint']:x for x in axis if sel(x)}
                    assert len(by)==16
                    for k,n in enumerate(names):
                        limit=.15 if jv[k] else .02
                        assert float(by[n]['limit'])==limit and int(by[n]['ok'])==int(a[k]<=limit)
                        mx['axis']=max(mx.get('axis',0),abs(float(by[n]['rmse'])-a[k]))
                    for key,x in dict(n=j-i,leg=rm(h[:,~jv]),wheel=rm(h[:,jv]),tilt=rm(tilt[i:j]),peak=max(tilt[i:j]),yaw=rm(yaw[i:j]),yaw_prior=rm(yp[i:j]),end=yaw[j-1],gyro=rm(gy[i:j]),gx=rm(gy[i:j,0]),gy=rm(gy[i:j,1]),gz=rm(gy[i:j,2]),axes=sum(a<=np.where(jv,.15,.02)),mit_q=rm(q[:,:12,0]),mit_dq=rm(q[:,12:,1])).items():
                        mx[key]=max(mx.get(key,0),abs(float(row[key])-x))
                    nrow+=1
        assert nrow==len(summary)
        print(folder,count,nrow,len(axis),mx)
        if starts:print('cut count, min/max ns',len(starts),np.min(starts,0),np.max(starts,0))
        assert max(mx.values())<1e-8
run()

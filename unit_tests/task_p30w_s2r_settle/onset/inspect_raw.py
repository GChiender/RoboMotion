import sys
from pathlib import Path
from s2r_clock.onset import *
from s2r_traction import speed
src,raw,prev,edge,resp=map(Path,sys.argv[1:])
old=load(src/'inputs.json')['data'];R=b.load(src,'D1L')['R']
bot,p=tune.make([1,.015,.05,.45,5.5],tune.BASE)
for name in old:
    a,x=full.data(old,name,raw,prev,R)
    br=[r for r in read(edge/'起转128.csv') if r['turn']==name]
    t=int(br[0]['mit_ns'])
    it=x['tc'].searchsorted(t)
    print(name,(t-a)/1e6,'ms', 'eligible:',[r['joint'][:2] for r in br if r['observable']=='1'])
    st=x['t']; i=st.searchsorted(t-100*MS,'right')-1; j=st.searchsorted(t-30*MS)
    ar=x['state']; w=b.W
    u=x["u"]
    r=b.imu_index(x,i)
    m=bot.model
    init=b.gravity.initial(dict(q=ar[i,:,0],dq=ar[i,:,1],imu=x['imu'][r]),R)
    k=speed.wheel_observer(m,ar[i:i+1,:,0],ar[i:i+1,:,1],init['imu'][None,[9,6,7,8]],init['imu'][None,3:6])
    print('gap mm',np.round(k['gap'][0]*1000,2),'initial w rad/s',np.round(ar[i,w,1],3),'roll',np.round(k['roll'][0],3),'gyro',np.round(init['imu'][3:6],3),'dqLeg',round(np.abs(ar[i,b.LEGS,1]).max(),2))
    print('last u',np.round(u[it-1,w,1],3),'recent dv_leg',round(np.max(np.abs(u[it-1,b.LEGS,0]-u[x['tc'].searchsorted(st[i]),b.LEGS,0])),4),'base w', np.round(np.median(ar[j:st.searchsorted(t),w,1],axis=0),3))
    sim=np.load(resp/f'{name}_fit1_100.npz')
    print('sim w',np.round(np.median(sim['dq'][(sim['t_ns']<t)&(sim['t_ns']>t-30*MS)][:,w],axis=0),3))

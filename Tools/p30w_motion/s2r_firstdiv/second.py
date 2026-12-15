"""Factorial interventions at the first diverging inference and actuator lag sensitivity."""
from .closed import *
from itertools import product
def call(world,seed,initial,commands,ages,lags):
    h,l,w=lags
    seq=np.repeat([h,l,w],[4,8,4])
    require((0<=seq).all() and (seq<40).all(),'delays')
    def delay(tape,old,n):
        return np.where((n%40<seq)[:,None],old if len(tape)==1 else tape[-2],tape[-1])
    with patch('s2r_firstdiv.closed.held_control',delay):
        return step_local(world,seed,initial,commands,ages)

def fields(v):
    rot=np.empty(9)
    mj.mju_quat2Mat(rot,v[3:7])
    return v[7:10],-rot[6:9]
def change(a,b,c,cmd,prefix,original):
    # At the first action the actor resets. By construction the only differences
    # at action 2 can be the five indicated observation channels.
    out=[]
    for mask in range(32):
        flags=maskbits(mask)
        w,g,q,dq,wh=[b[j] if f else a[j] for j,f in enumerate(flags)]
        feed=Feed(prior.Driver('zero'),False)
        feed.driver.mode=False
        m=feed.action(True,*c,cmd[0])
        np.testing.assert_array_equal(m,prefix[0])
        now=feed.action(True,w,g,q,np.r_[dq,wh],cmd[1])
        if mask==0:np.testing.assert_array_equal(now,prefix[1])
        d=prior.active((now-original)[None])[0]
        out.append(dict(mask=mask,hip=rms(d[:4]),leg8=rms(d[4:12]),wheel=rms(d[12:]),hit=int(not len(missed(d[None])))))
    require(out[-1]['hit']==1,'input substitution')
    return out
def run(dest):
    dest.mkdir()
    x=prepare()
    base=read(HERE/'闭环/轨迹.csv')
    measurements=[];swaps=[];allruns=[];second=[]
    for s,k in zip(x.sg,np.flatnonzero(x.mode&~np.r_[True,x.mode[:-1]]),strict=True):
        label=s['clip']
        b=int(x.st[k]);cut=b-3*STEP
        grid=np.arange(cut,b+480*MS,STEP,dtype=np.int64)
        seed,_=construct(x,cut)
        raw=arm_tape('record',cut,grid,x.tx,x.u,None,None)
        initial=past(x.u,x.tx,cut)[-1]
        jj=int(past(x.jt,x.jt,cut)[-1]);gg=int(past(x.it,x.it,cut)[-1])
        j,g=age(b,jj,STEP),age(b,gg,STEP)
        cmd=x.z['shaped'][k:k+48:2]
        data,jt,it=observed(x,0,0,np.array([b,b+20*MS])-2*MS)
        c=[v[0] for v in data]
        real=[v[1] for v in data]
        truth=(*real[:3],real[3][:12],real[3][12:])
        for hip,legs,wheel in product([8,0],[0,8],[0,11]):
            key=dict(clip=label,hip_ms=hip*.5,leg_ms=legs*.5,wheel_ms=wheel*.5)
            h,t,u,p=call(x.world,seed,initial,cmd,(j,g),(hip,legs,wheel))
            y=h[43-j]
            src=(*fields(h[43-g]),y[10:26],y[26:38],y[38:42])
            orig=x.real[k+2]
            out=calculate(x,label,'causal',seed,b,grid,'sampled',(h,t,u),raw)
            for d in out:allruns.append(dict(**d,hip_ms=hip*.5,leg_ms=legs*.5,wheel_ms=wheel*.5))
            dd=prior.active((p[1]-orig)[None])[0]
            second.append(dict(**key,hip=rms(dd[:4]),leg8=rms(dd[4:12]),wheel=rms(dd[12:]),
                               gyro_in=rms(src[0]-truth[0]),q_in=rms(src[2][:12]-truth[2][:12]),
                               v_in=rms(src[3]-truth[3]),wheel_in=rms(src[4]-truth[4])))
            if (hip,legs,wheel)!=(8,0,0):continue
            ref0,=[v for v in base if v['arm']=='sampled' and v['clip']==label and v['ms']=='480']
            require(out[-1]['trace']==ref0['trace'],'baseline')
            for row in change(src,truth,c,cmd,p,orig):swaps.append(dict(clip=label,**row))
            for idx,tag in enumerate(['gyro','gravity','q','dq','wheel']):
                count=[3,3,12,12,4][idx]
                axis=['x','y','z'] if idx<2 else ref.AXES[-4:] if idx==4 else ref.AXES[:12]
                for n in range(count):
                    measurements.append(dict(clip=label,signal=tag,axis=axis[n],real=truth[idx][n],sim=src[idx][n],
                       sim_ns=int(grid[43-(g if idx<2 else j)]),real_ns=int(x.it[it[1]] if idx<2 else x.jt[jt[1]])))
    dump(dest/'通道.csv',swaps);dump(dest/'反馈.csv',measurements)
    dump(dest/'时差.csv',second);dump(dest/'轨迹.csv',allruns)
    put(dest/'来源.json',dict(plan=sha(HERE/'二拍.md'),code=sha(Path(__file__)),base=sha(HERE/'闭环/轨迹.csv')))
    for a in (0,1,2,4,8,16,23,27,30,31):
        print('mask',a,*[round(rms(np.array([z[k] for z in swaps if z['mask']==a])),5) for k in ['hip','leg8','wheel']])
    for lag in product([4.,0.],[0.,4.],[0.,5.5]):
        for src in (second,[r for r in allruns if r['ms']==480]):
            print(lag,*[round(rms(np.array([z[k] for z in src if (z['hip_ms'],z['leg_ms'],z['wheel_ms'])==lag])),5) for k in ['hip','leg8','wheel']])
if __name__=='__main__':run(Path(sys.argv[1]))

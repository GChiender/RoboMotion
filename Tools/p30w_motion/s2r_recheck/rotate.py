"""Apply the frozen sit hypotheses to independent integrations of the original turn policy."""
import csv,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from .support import st,require,write,sha,MS
from s2r_transfer import timed

GRID=[(sit,ratio,loss,gain,ms) for sit,ratio,loss in
    [(False,100,0.),(True,100,0.),(True,3,0.),(True,3,1.5)]
    for gain in (1.,.5) for ms in (0,5)]


def delays(names,sit,ms):
    require(sorted(names)==sorted(st.dyn.JOINTS) and ms in (0,5),'axes')
    values={k:(8 if k.endswith('_hip_joint') else 12 if sit and k in
        ('FL_calf_joint','FR_calf_joint') else ms*2 if k.endswith('_foot_joint') else 0) for k in names}
    return np.array([values[k] for k in names],int)[:,None]


def profile(t,u,ts,v,tau):
    ix=t.searchsorted(ts,'right')-1
    require(len(ts)>0 and ix.min()>=3 and np.all(np.diff(ts)>0) and np.all(np.diff(t)>0),'timing')
    require(not u[:,[2,3]].any(),'nonzero ff or kp')
    j=t.searchsorted(ts-5*MS,'right')-1
    r=lambda x:float(np.sqrt(np.mean(x*x)))
    val=lambda k:u[k,4]*(u[k,1]-v)
    a,b,c=val(ix),val(ix-3),val(j)
    return dict(samples=len(v),gain=float((b@tau)/(b@b)) if r(b)>=.05 else None,
        median_age_ms=float(np.median(ts-t[ix-3])/MS),unit_0=r(tau-a),half_0=r(tau-.5*a),
        half_3=r(tau-.5*b),half_5ms=r(tau-.5*c),rms_input=r(b))


def readback(raw,src):
    rows=[]
    def log(name,t,x,ts,q,a,b,trim):
        k=(ts>=a+trim)&(ts<b-trim)
        require(np.diff(ts[k]).max()<=4*MS,'gap')
        ids=(t>=ts[k][0]-20*MS)&(t<=ts[k][-1])
        require(np.diff(t[ids]).max()<=4*MS,'gap target')
        for i in range(3,16,4):
            rows.append(dict(segment=name,joint=st.dyn.JOINTS[i],
                **profile(t[ids],x[ids,i],ts[k],q[k,i,1],q[k,i,2])))
    for n in st.CASE:
        w,spans,_=st.read_case(src/'跨场原片',n)
        log(n,w['raw_target_send_ns'],w['raw_target'],w['send_ns'],np.stack([w['q'],w['dq'],w['tau']],2),
            *spans[-2][1:],20*MS)
    require(list(raw['joint_names'])==list(st.dyn.JOINTS),'layout')
    for name,(a,b) in zip(['D_L1','D_R1','D_L2','D_R2'],raw['turn_command_board_ns']):
        log(name,raw['target_board_ns'],raw['target'],raw['state_board_ns'],raw['state'],a,b,1000*MS)
    return rows


class Transfer(timed.Aligned):
    def __init__(self,raw,grid,p):
        super().__init__(raw,grid,timed.SYNC)
        sit,ratio,loss,gain,ms=p
        w=self.world
        m=w.model
        names=self.actor.driver.walk.names
        self.delay=delays(names,sit,ms)
        self.events=timed.sequence(4,10,sorted(set(map(int,self.delay[:,0]))))
        if sit:
            for leg in ['FL','RL','FR','RR']:
                m.geom(leg+'_thigh_1').solref[:]=[.055,1.]
            for leg in ['FL','FR']:
                j=m.joint(leg+'_calf_joint').dofadr[0]
                require(m.dof_frictionloss[j]==4.5 and m.dof_solref[j,0]==.002,'friction')
                m.dof_solimp[j,:2]=.89
        m.opt.impratio=ratio
        for name in names:
            if name.endswith('_foot_joint'):
                m.dof_frictionloss[m.joint(name).dofadr[0]]=loss
                m.actuator('motor_'+name).gainprm[0]=gain
        w.reset()
        d=w.data
        for _ in range(80):
            act=self.actor.step(d.qvel[3:6],w.gravity(),d.qpos[w.qi],d.qvel[w.vi],[0.,0.,0.])
            if w.previous is None:
                w.previous=act.copy()
                w.previous[:,0]=self.actor.q0
                w.previous[:,1]=0.
            cuts=sorted(set([0,40]+list(map(int,self.delay[:,0]))))
            for a,b in zip(cuts,cuts[1:]):self._advance(np.where(self.delay>a,w.previous,act),b-a)
            w.previous=act
            w.steps+=1
        self.epoch=d.time
        self.prior_target=w.previous
        self.omega,self.down=d.qvel[3:6].copy(),w.gravity()
        self.pos=d.qpos[w.qi]
        self.vel=d.qvel[w.vi]


def one(args):
    rawpath,src,out,i,split=args
    raw=timed.load_raw(rawpath)
    data=timed.group(raw,split)
    p=GRID[i]
    actor=Transfer(raw,data['board'],p)
    row,arr=timed.compare(actor,data,raw)
    ticks,j,k=arr['sensor_tick'].T
    require(np.all(ticks[1:]-j[1:]==4) and np.all(ticks[1:]-k[1:]==10),'sensor ages')
    if i==0:
        with np.load(src/'时序'/f'g{split+1}_4_10_-1.npz') as z:
            for key in z:np.testing.assert_array_equal(arr[key],z[key])
    file=out/f'g{split+1}_m{i:02d}.npz'
    with file.open('xb') as f:np.savez_compressed(f,**arr,delay_ticks=actor.delay)
    row.update(model=i,params=p,split=split,trace=file.name,sha256=sha(file))
    return row


def csv_out(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def run(raw,src,out):
    out.mkdir()
    write(out/'plan.json',dict(columns=['sit','impratio','wheel_loss','wheel_gain','wheel_delay_ms'],
        grid=GRID,script=sha(Path(__file__)),input=sha(raw),scope='same session diagnostic'))
    diag=readback(timed.load_raw(raw),src)
    csv_out(out/'回读比例.csv',diag)
    with ProcessPoolExecutor(max_workers=7) as pool:
        rows=list(pool.map(one,[(raw,src,out,i,split) for split in (0,1) for i in range(len(GRID))]))
    write(out/'scores.json',rows)
    axes=[];rolling=[]
    for x in rows:
        timed.print_result(x)
        for j,v in zip(x['joint_order'],x['per_axis_rmse_rad_or_rad_s']):
            axes.append(dict(group=x['split']+1,model=x['model'],joint=j,rmse=v,
                     unit='rad/s' if j.endswith('_foot_joint') else 'rad'))
        for direction in ('left','right'):
            for n,r in zip(st.dyn.JOINTS[3::4],x[direction]):
                rolling.append(dict(group=x['split']+1,model=x['model'],direction=direction,joint=n,**r))
    csv_out(out/'逐轴.csv',axes)
    csv_out(out/'轮速相位.csv',rolling)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))

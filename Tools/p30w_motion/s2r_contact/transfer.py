"""Transfer the wheel fits to free-running whole-body ONNX without measured state input."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from s2r_recheck import doubles,rotate
from s2r_recheck.support import st,require,sha,write
from s2r_transfer import timed
from s2r_recheck.rotate import csv_out


def set_spin(m,params):
    gain,arm,drag,loss,delay=params
    require(0<gain<=1 and min(arm,drag,loss,delay)>=0 and 2*delay==int(2*delay) and delay<=8.5,'parameters')
    for name in st.dyn.JOINTS[3::4]:
        i=m.joint(name).dofadr[0]
        m.dof_armature[i]=arm
        m.dof_damping[i]=drag
        m.dof_frictionloss[i]=loss
        m.actuator('motor_'+name).gainprm[0]=gain
    if arm:mj.mj_setConst(m,mj.MjData(m))


def model(params,base):
    require(base in ('sr9','width'),'base')
    bot,par=doubles.model(base,None)
    set_spin(bot.model,params)
    for n in st.dyn.JOINTS[3::4]:par[n]['delay_ms']=params[-1]
    return bot,par


def variants(frozen):
    p=frozen['models']
    gain,arm,b,loss,t=p['fit1']
    require(frozen['lowest']==p['fit1'],'best changed')
    return {**{n:p[n] for n in ('stock','fit0','fit1')},'delay':[1.,0.,1.,0.,t],
            'motor':[gain,arm,b,loss,0.],'drag':[1.,0.,b,0.,0.],
            'rotor':[1.,arm,1.,0.,0.],'passive':[gain,0.,b,loss,t]}


class Independent(timed.Aligned):
    def __init__(self,raw,grid,p,base):
        super().__init__(raw,grid,timed.SYNC)
        w=self.world
        m=w.model
        bot,par=model(p,base)
        for attr in ('geom_solref','dof_solimp','dof_solref'):
            getattr(m,attr)[:]=getattr(bot.model,attr)
        m.opt.impratio=bot.model.opt.impratio
        set_spin(m,p)
        names=self.actor.driver.walk.names
        self.delay=np.array([int(par[n]['delay_ms']*2) for n in names])[:,None]
        ticks=sorted(set(map(int,self.delay[:,0])))
        self.events=timed.sequence(4,10,ticks)
        w.reset()
        d=w.data
        cuts=sorted(set([0,40]+ticks))
        for _ in range(80):
            act=self.actor.step(d.qvel[3:6],w.gravity(),d.qpos[w.qi],d.qvel[w.vi],[0.,0.,0.])
            if w.previous is None:
                w.previous=act.copy()
                w.previous[:,0]=self.actor.q0
                w.previous[:,1]=0.
            for a,b in zip(cuts,cuts[1:]):self._advance(np.where(self.delay>a,w.previous,act),b-a)
            w.previous=act
            w.steps+=1
        self.epoch=d.time
        self.prior_target=w.previous
        self.omega,self.down=d.qvel[3:6].copy(),w.gravity()
        self.pos=d.qpos[w.qi]
        self.vel=d.qvel[w.vi]


def one(args):
    rawpath,old,out,g,base,key,p=args
    raw=timed.load_raw(rawpath)
    src=timed.group(raw,g-1)
    actor=Independent({k:raw[k] for k in ('cmd','cmd_board_ns')},src['board'],p,base)
    score,a=timed.compare(actor,src,raw)
    if key=='stock':
        f=old/'原厂转向'/f'g{g}_m{0 if base=="sr9" else 8:02d}.npz'
        with np.load(f) as z:
            for k,v in a.items():np.testing.assert_array_equal(v,z[k])
    path=out/f'g{g}_{base}_{key}.npz'
    with path.open('xb') as f:np.savez_compressed(f,**a,delay_ticks=actor.delay)
    return dict(score,group=g,base=base,key=key,params=p,file=path.name,sha256=sha(path))


def run(raw,frozen,old,out):
    out.mkdir()
    spec=variants(json.loads(frozen.read_text()))
    jobs=[(raw,old,out,g,b,k,p) for g in (1,2) for b in ('sr9','width') for k,p in spec.items()
          if b=='sr9' or k in ('stock','fit0','fit1')]
    write(out/'plan.json',dict(raw=sha(raw),model=sha(frozen),script=sha(Path(__file__)),spec=spec,n=len(jobs)))
    with ProcessPoolExecutor(max_workers=6) as pool:results=list(pool.map(one,jobs))
    write(out/'scores.json',results)
    rows=[]
    for r in results:
        info={k:r[k] for k in ['group','base','key','pass_count','yaw_rmse_deg','worst_leg_rmse',
            'worst_wheel_rmse','tilt_error_deg','tilt_error_peak_deg','stable']}
        print(*info.values())
        for n,v in zip(r['joint_order'],r['per_axis_rmse_rad_or_rad_s']):
            rows.append(dict(**info,gyro_max=max(r['gyro_xyz_rmse']),joint=n,rmse=v))
    csv_out(out/'整机转向.csv',rows)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))

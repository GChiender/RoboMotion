#!/home/operator/miniconda3/envs/p30-sim2sim/bin/python -B
"""P30W offline live ONNX inference in MuJoCo. No recording, robot or training."""
import argparse
import copy
from pathlib import Path
import sys
import time

import glfw
import numpy as np
from policy_input import Actor
from view_p30w import SOURCE, Viewer, visuals, mj, dyn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'intake'))
from replay_group import _load


def demo(t):
    # These are direct SI commands for simulation. No board-side state machine.
    x=t%20.
    vx=np.interp(x,[0,.3,1.2,4,5,8,9,12,13,14,15,17,18,20],
                 [0,0,.36,.36,.21,.21,.36,.36,0,0,-.24,-.24,0,0])
    yaw=np.interp(x,[0,4,5,8,9,12,13,14,15,20],[0,0,.44,.44,0,0,-.38,-.38,0,0])
    return (vx,0.,yaw)


class World:
    """Closed-loop policy and SR9 dynamics. Every joint map uses names."""
    def __init__(self):
        self.actor=Actor()
        card,robots=_load(SOURCE)
        self.robot=robots['ref_j']
        self.model=m=copy.copy(self.robot.model)
        self.data=mj.MjData(m)
        ids=[m.joint(n).id for n in self.actor.names]
        self.qi=m.jnt_qposadr[ids]
        self.vi=m.jnt_dofadr[ids]
        self.ai=[m.actuator('motor_'+n).id for n in self.actor.names]
        idx=[dyn.JOINTS.index(n) for n in self.actor.names]
        delay,drag=dyn.parameter_arrays(card['effective_parameters'])
        m.dof_damping[self.vi]+=drag[idx]
        self.limit=self.robot.limits[idx]
        self.delay=delay[idx]//dyn.STEP_NS
        m.opt.timestep=dyn.STEP_NS*1.e-9
        self.period=round(self.actor.dt/m.opt.timestep)
        if (np.any(delay%dyn.STEP_NS) or self.delay.max()>=self.period
                or not np.isclose(self.period*m.opt.timestep,self.actor.dt)):
            raise ValueError('policy clock and actuator delay mismatch')
        self.reset()

    def reset(self):
        m,d=self.model,self.data
        mj.mj_resetData(m,d)
        self.actor.reset()
        d.qpos[:3]=0
        d.qpos[3:7]=[1.,0.,0.,0.]
        d.qpos[self.qi]=self.actor.q0
        mj.mj_kinematics(m,d)
        d.qpos[2]=dyn.ground_height(m,d)
        mj.mj_forward(m,d)
        self.previous=None
        self.steps=0

    def gravity(self):
        rot=np.empty(9)
        mj.mju_quat2Mat(rot,self.data.qpos[3:7])
        return -rot[6:9]

    def step(self,command):
        m,d=self.model,self.data
        mit=self.actor.step(d.qvel[3:6],self.gravity(),d.qpos[self.qi],d.qvel[self.vi],command)
        # At the first tick the preceding policy target is unknown. Hold nominal pose.
        if self.previous is None:
            self.previous=mit.copy()
            self.previous[:,0]=self.actor.q0
            self.previous[:,1]=0.
        delayed=np.where(self.delay[:,None]>0,self.previous,mit)
        split=self.delay.max()
        if np.any((self.delay!=0)&(self.delay!=split)):
            raise ValueError('unexpected actuator delay profile')
        for active,count in ((delayed,split),(mit,self.period-split)):
            q,dq,ff,kp,kd,effort=active.T
            cap=np.minimum(effort,self.limit)
            for _ in range(count):
                tau=ff+kp*(q-d.qpos[self.qi])+kd*(dq-d.qvel[self.vi])
                d.ctrl[self.ai]=np.clip(tau,-cap,cap)
                mj.mj_step(m,d)
        self.previous=mit
        self.steps+=1
        if (any(x.number for x in d.warning) or not np.isfinite(d.qpos).all()
                or not np.isfinite(d.qvel).all()):
            raise RuntimeError('MuJoCo integration fault')


KEYS={
    glfw.KEY_W:(.36,0.,0.), glfw.KEY_S:(-.24,0.,0.),
    glfw.KEY_A:(0.,.18,0.), glfw.KEY_D:(0.,-.18,0.),
    glfw.KEY_Q:(0.,0.,.4), glfw.KEY_E:(0.,0.,-.4),
}


class Window:
    """Draw a separate visual mesh model, without advancing or modifying the plant."""
    home=Viewer.home
    scroll=Viewer.scroll
    panel=Viewer.panel

    def __init__(self,world,args):
        self.world=world
        self.args=args
        self.auto=not args.manual
        self.paused=False
        self.fault=False
        self.last_cursor=None
        self.physics=world.model
        self.visual=visuals(world.robot.sources['urdf'],self.physics)
        self.vdata=mj.MjData(self.visual)
        self.option=mj.MjvOption()
        self.option.geomgroup[3:]=0
        self.option.sitegroup[:]=0
        self.camera=mj.MjvCamera()
        self.home()
        self.scene=mj.MjvScene(self.visual,maxgeom=500)
        width,height=glfw.get_video_mode(glfw.get_primary_monitor()).size
        glfw.window_hint(glfw.VISIBLE,glfw.FALSE)
        self.win=glfw.create_window(min(1540,int(width*.86)),min(900,int(height*.81)),
            'P30W   |   MuJoCo   ·   原厂 ONNX 策略实时推理   ·   仅仿真',None,None)
        if not self.win:
            raise RuntimeError('No OpenGL window')
        glfw.make_context_current(self.win)
        glfw.swap_interval(0 if args.check else 1)
        self.context=mj.MjrContext(self.visual,150 if width>=1700 else 100)
        glfw.set_key_callback(self.win,self.key)
        glfw.set_cursor_pos_callback(self.win,self.drag)
        glfw.set_scroll_callback(self.win,self.scroll)
        self.command=np.zeros(3)
        if not args.check:
            glfw.show_window(self.win)

    def drag(self,w,x,y):
        if glfw.get_mouse_button(w,glfw.MOUSE_BUTTON_RIGHT):
            self.last_cursor=None
            return
        Viewer.drag(self,w,x,y)

    def key(self,w,key,scan,action,mods):
        if action!=glfw.PRESS:
            return
        if key==glfw.KEY_ESCAPE:
            glfw.set_window_should_close(w,True)
        elif key==glfw.KEY_SPACE:
            self.paused=not self.paused
        elif key==glfw.KEY_R:
            self.world.reset()
            self.command[:]=0
            self.paused=self.fault=False
        elif key==glfw.KEY_H:
            self.home()
        elif key==glfw.KEY_M:
            self.auto=not self.auto
        elif key in KEYS:
            self.auto=False

    def tick(self):
        if self.auto:
            self.command[:]=demo(self.world.data.time)
        else:
            self.command[:]=0
            for k,v in KEYS.items():
                if glfw.get_key(self.win,k)==glfw.PRESS:
                    self.command+=v
        self.world.step(self.command)
        self.fault=self.world.gravity()[2]>-.5 or self.world.data.qpos[2]<.15

    def draw(self):
        d=self.world.data
        self.camera.lookat[:2]=d.qpos[:2]
        w,h=glfw.get_framebuffer_size(self.win)
        if not w or not h:
            return
        state='TILT - PRESS R' if self.fault else ('PAUSE' if self.paused else 'LIVE')
        mode='AUTO' if self.auto else 'MANUAL'
        rot=np.empty(9)
        mj.mju_quat2Mat(rot,d.qpos[3:7])
        vx,vy,_=rot.reshape(3,3).T @ d.qvel[:3]
        x,y,z=self.command
        top=(f'P30W    /    ONNX  50 Hz    /    SR9 ref_j    /    SIM ONLY    /    {mode}    {state}    {d.time:6.2f} s\n'
             f'Command    {x:+.2f}    {y:+.2f} m/s     {z:+.2f} rad/s\n'
             f'Sim body    {vx:+.2f}    {vy:+.2f} m/s     {d.qvel[5]:+.2f} rad/s')
        bottom=('W S  forward / back     A D  strafe     Q E  turn     M  auto / manual\n'
                'Space  pause     R  reset     Drag  orbit     Scroll  zoom     H  camera     Esc  exit')
        if self.args.check:
            mj.mj_kinematics(self.physics,d)
            self.display_expected=d.xpos.copy()
        self.panel(mj.MjrRect(0,0,w,h),d.qpos,top,bottom)
        glfw.swap_buffers(self.win)

    def run(self):
        try:
            if self.args.check:
                for i in range(1000):
                    self.tick()
                    if self.fault:
                        raise RuntimeError('demo lost balance')
                    if (i+1)%100==0:
                        self.draw()
                        print(f'{i+1:4} calls  t={self.world.data.time:.2f}s   xyz={self.world.data.qpos[:3].round(3)}',flush=True)
                return
            self.draw()
            deadline=time.monotonic()
            next_draw=deadline
            while not glfw.window_should_close(self.win):
                glfw.poll_events()
                now=time.monotonic()
                if self.paused or self.fault or glfw.get_window_attrib(self.win,glfw.ICONIFIED):
                    deadline=now
                    glfw.wait_events_timeout(.05)
                elif now<deadline:
                    glfw.wait_events_timeout(min(.01,deadline-now))
                    continue
                else:
                    self.tick()
                    deadline=max(deadline+self.world.actor.dt,now-.08)
                if now>=next_draw:
                    self.draw()
                    next_draw=now+.012
        finally:
            self.context.free()
            glfw.destroy_window(self.win)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='hidden 20 s demo verification')
    parser.add_argument('--manual',action='store_true',help='start in keyboard mode')
    args=parser.parse_args()
    if args.check and args.manual:
        parser.error('the check runs in automatic mode only')
    world=World()
    if not glfw.init():
        raise SystemExit('A graphical desktop is required')
    try:
        Window(world,args).run()
    finally:
        glfw.terminate()


if __name__=='__main__':
    main()

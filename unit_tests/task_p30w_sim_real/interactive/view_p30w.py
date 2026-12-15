#!/home/operator/miniconda3/envs/p30-sim2sim/bin/python -B
"""Interactive P30W MuJoCo simulation. No robot, video or policy-training process."""
import argparse
from pathlib import Path
import sys
import time
from unittest.mock import patch
import glfw
import numpy as np
from live_clock import previous, phase, advance
from display_pose import display_angles

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hip'))
from verify import fixed
from fit import MJ as mj, dyn, model, native, history, windows_checked, read, sha

SOURCE=Path.home()/'Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01'
LABEL={'init':'Ready','rise':'Stand up','hold':'Hold','sit':'Sit down','release':'Release','late':'Settle','end':'End'}
SPEED=(.1,.25,.5,1.,2.)
MODES={'inertia':'SR8','baseline':'SR7','ref_all':'SR9 ref','ref_j':'SR9 ref + J'}
TITLE='P30W  |  MuJoCo 实时仿真    ·    左侧动力学    /    右侧实测姿态重建'


class Restart(Exception):
    pass


class Quit(Exception):
    pass


def visuals(urdf,physical):
    # Vendor meshes are used only in mjv_updateScene, never in the contact solver.
    visual=mj.MjModel.from_xml_path(str(Path(urdf).with_name('scene.xml')))
    for attr in ('jnt_qposadr','jnt_bodyid','body_parentid','jnt_axis','body_pos','body_quat'):
        np.testing.assert_allclose(getattr(visual,attr),getattr(physical,attr),atol=1e-10,rtol=0)
    for i in range(1,physical.njnt):
        if physical.joint(i).name!=visual.joint(i).name:
            raise ValueError('visual and simulation order differ')
    for g in range(visual.ngeom):
        if visual.geom_bodyid[g]==0:
            if visual.geom(g).name!='floor':
                visual.geom_group[g]=4
        elif visual.geom_group[g]==0:
            part=visual.body(visual.geom_bodyid[g]).name.split('_')[-1]
            visual.geom_rgba[g]=dict(foot=(.08,.11,.16,1),hip=(.11,.45,.64,1),
                                 calf=(.23,.29,.36,1),thigh=(.83,.88,.93,1)).get(part,(.75,.83,.89,1))
    visual.mat_reflectance[:]=.05
    visual.vis.headlight.diffuse[:]=.47
    visual.vis.headlight.ambient[:]=.38
    visual.light_diffuse[:]=.45
    return visual


def support_variants(source):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'contact'))
    from geometry import bundle,build,HERE
    base,spec,_,_,p,_=bundle(source)
    main=source/'支撑与响应复验'
    for name,folder in [('ref_all',main),('ref_j',main/'补充')]:
        ix=read(folder/'index.json')
        if ix['fixed_sha256']!=sha(folder/'fixed.json'):
            raise ValueError('SR9 configuration changed')
        f=read(folder/'fixed.json')
        if (f['previous_index_sha256']!=sha(source/'后髋惯量与阻尼对照/index.json')
                or any(sha(HERE/file)!=h for file,h in f['code'].items())
                or (folder!=main and f['main_hash']!=sha(main/'index.json'))):
            raise ValueError('SR9 provenance changed')
        profile=f['profiles'][name]
        bot=build(base,spec,p,profile)
        if dyn.model_fingerprint(bot)!=profile['fingerprint']:
            raise ValueError('SR9 plant mismatch')
        yield name,bot,folder,ix


class Viewer:
    def __init__(self,args):
        self.args=args
        self.case=args.case
        self.profile=args.profile
        self.speed=SPEED.index(args.speed)
        self.paused=False
        self.split=True
        self.restart=False
        self.last_cursor=None
        self.root=args.source/'后髋惯量与阻尼对照'
        base,spec,self.cfg,study,profiles=fixed(args.source,self.root)
        self.index=read(self.root/'index.json')
        if self.index['frozen_sha256']!=sha(self.root/'frozen.json'):
            raise ValueError('frozen model changed')
        self.models={'baseline':base}
        x=profiles['inertia']
        self.models['inertia']=model(base,spec,x['added_j'],x['added_b'])
        for k,bot in self.models.items():
            if dyn.model_fingerprint(bot)!=profiles[k]['fingerprint']:
                raise ValueError('plant mismatch')
        self.records={k:(self.root,self.index) for k in self.models}
        self.variant='baseline'
        if args.profile in ('ref_all','ref_j'):
            self.variant=args.profile
            for k,bot,folder,index in support_variants(args.source):
                self.models[k]=bot
                self.records[k]=(folder,index)
        self.meta,self.raw=native(args.source,'A')
        self.windows=study['windows']
        self.physics=base.model
        self.reference=mj.MjData(self.physics)
        self.qi=self.physics.jnt_qposadr[[self.physics.joint(n).id for n in dyn.JOINTS]]
        self.leg=[i for i,n in enumerate(dyn.JOINTS) if not n.endswith('_foot_joint')]
        self.visual=visuals(self.cfg['urdf'],self.physics)
        self.vdata=mj.MjData(self.visual)
        self.option=mj.MjvOption()
        self.option.geomgroup[3:]=0
        self.option.sitegroup[:]=0
        self.camera=mj.MjvCamera()
        self.home()
        self.scene=mj.MjvScene(self.visual,maxgeom=500)
        width,height=glfw.get_video_mode(glfw.get_primary_monitor()).size
        glfw.window_hint(glfw.VISIBLE,glfw.FALSE)
        self.win=glfw.create_window(min(1680,int(width*.88)),min(860,int(height*.8)),TITLE,None,None)
        if not self.win:
            raise RuntimeError('GLFW window failed')
        glfw.make_context_current(self.win)
        glfw.swap_interval(0 if args.check else 1)
        fs=150 if glfw.get_framebuffer_size(self.win)[0]>1400 else 100
        self.context=mj.MjrContext(self.visual,fs)
        glfw.set_key_callback(self.win,self.key)
        glfw.set_cursor_pos_callback(self.win,self.drag)
        glfw.set_scroll_callback(self.win,self.scroll)
        if not args.check:
            glfw.show_window(self.win)

    def home(self):
        self.camera.lookat[:]=[0,0,.32]
        self.camera.azimuth=114
        self.camera.elevation=-17
        self.camera.distance=2.00

    def key(self,w,key,scan,action,mods):
        if action!=glfw.PRESS:
            return
        if key==glfw.KEY_SPACE:
            self.paused=not self.paused
        elif key==glfw.KEY_ESCAPE:
            glfw.set_window_should_close(w,True)
        elif key==glfw.KEY_V:
            self.split=not self.split
        elif key==glfw.KEY_H:
            self.home()
        elif key in (glfw.KEY_EQUAL,glfw.KEY_UP,glfw.KEY_KP_ADD):
            self.speed=min(len(SPEED)-1,self.speed+1)
        elif key in (glfw.KEY_MINUS,glfw.KEY_DOWN,glfw.KEY_KP_SUBTRACT):
            self.speed=max(0,self.speed-1)
        elif key in (glfw.KEY_1,glfw.KEY_2,glfw.KEY_3,glfw.KEY_R,glfw.KEY_B):
            if key==glfw.KEY_B:
                self.profile=self.variant if self.profile=='inertia' else 'inertia'
            elif key!=glfw.KEY_R:
                self.case='A'+str(key-glfw.KEY_0)
            self.restart=True
            self.paused=False

    def drag(self,w,x,y):
        old=self.last_cursor
        self.last_cursor=x,y
        if old is None:
            return
        h=max(1,glfw.get_window_size(w)[1])
        if glfw.get_mouse_button(w,glfw.MOUSE_BUTTON_LEFT):
            mode=mj.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(w,glfw.MOUSE_BUTTON_RIGHT):
            mode=mj.mjtMouse.mjMOUSE_MOVE_V
        else:
            return
        mj.mjv_moveCamera(self.visual,mode,(x-old[0])/h,(y-old[1])/h,self.scene,self.camera)

    def scroll(self,w,x,y):
        self.camera.distance=np.clip(self.camera.distance*np.exp(-.1*y),.4,8.)

    def panel(self,rect,q,top,bottom):
        self.vdata.qpos[:]=display_angles(q,self.physics.qpos0)
        mj.mj_kinematics(self.visual,self.vdata)
        if self.args.check:
            np.testing.assert_allclose(self.vdata.xpos,self.display_expected,atol=1e-9,rtol=0)
        mj.mj_camlight(self.visual,self.vdata)
        mj.mjv_updateScene(self.visual,self.vdata,self.option,None,self.camera,
                           mj.mjtCatBit.mjCAT_ALL,self.scene)
        mj.mjr_render(rect,self.scene,self.context)
        for pos,txt in [(mj.mjtGridPos.mjGRID_TOPLEFT,top),(mj.mjtGridPos.mjGRID_BOTTOMLEFT,bottom)]:
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL,pos,rect,txt,'',self.context)

    def draw(self,d):
        stamp=self.start+round(d.time*1e9)
        j=previous(self.real['tj'],stamp)
        i=previous(self.real['tu'],stamp)
        # The measured pane has no surveyed XYZ. Infer height above the floor
        # using the selected support geometry. Never copy it to simulator data.
        q=self.reference.qpos
        if j is not None and i is not None:
            q[:3]=0
            quat=self.real['imu'][i,[9,6,7,8]]
            q[3:7]=quat/np.linalg.norm(quat)
            q[self.qi]=self.real['q'][j]
            mj.mj_kinematics(self.physics,self.reference)
            q[2]=dyn.ground_height(self.physics,self.reference)
            err=d.qpos[self.qi[self.leg]]-q[self.qi[self.leg]]
            ref=f'IMU + joints    |    inferred height    |    leg RMS {np.mean(err**2)**.5:.4f} rad'
        else:
            q[:]=d.qpos
            ref='Initializing'
        w,h=glfw.get_framebuffer_size(self.win)
        if not w or not h:
            return
        mid=w//2 if self.split else w
        run='PAUSE' if self.paused else 'LIVE'
        mode=MODES[self.profile]
        state=LABEL[phase(self.window['spans'],stamp)]
        top=f'P30W    /    {mode}   {self.case}    /    {state}    {d.time:05.2f} s    {SPEED[self.speed]:g}x   {run}'
        if self.args.check:
            self.expected.qpos[:]=d.qpos
            mj.mj_kinematics(self.physics,self.expected)
            self.display_expected=self.expected.xpos
        self.panel(mj.MjrRect(0,0,mid,h),d.qpos,top,'SPACE pause   R restart   1-3 trial   B model   +/- speed   V split')
        if self.split:
            if self.args.check:
                mj.mj_kinematics(self.physics,self.reference)
                self.display_expected=self.reference.xpos
            note='Assumed hip refs' if self.profile.startswith('ref_') else 'Measured pose'
            self.panel(mj.MjrRect(mid+2,0,w-mid-2,h),q,ref,note+'   /   Drag orbit   Right drag pan   Scroll zoom   H reset')
            mj.mjr_rectangle(mj.MjrRect(mid,0,2,h),.06,.16,.23,1.)
        glfw.swap_buffers(self.win)

    def __getattr__(self,key):
        return getattr(mj,key)

    def mj_step(self,m,d):
        # Called by the unmodified MIT integrator. The GUI never mutates m or d.
        mj.mj_step(m,d)
        if d.time<self.next_frame:
            return
        while True:
            glfw.poll_events()
            if glfw.window_should_close(self.win):
                raise Quit
            if self.restart:
                self.restart=False
                raise Restart
            self.draw(d)
            if self.args.check:
                self.next_frame=d.time+4.
                break
            if self.paused:
                glfw.wait_events_timeout(.04)
            else:
                remaining=1/60-(time.monotonic()-self.last)
                if remaining>0:
                    time.sleep(remaining)
            now=time.monotonic()
            self.next_frame=advance(self.next_frame,now-self.last,SPEED[self.speed],self.paused)
            self.last=now
            if not self.paused:
                break

    def simulate(self):
        self.window=self.windows[self.case]
        inputs,proof=windows_checked(self.meta,self.raw,self.window)
        hist=history(self.raw,inputs)
        self.physics=self.models[self.profile].model
        self.reference=mj.MjData(self.physics)
        if self.args.check:
            self.expected=mj.MjData(self.physics)
        folder,index=self.records[self.profile]
        ref=folder/'curves'/f'{self.case}-{self.profile}.json'
        if sha(ref)!=index['table'][self.case][self.profile]:
            raise ValueError('reference hash changed')
        record=read(ref)
        if record['window']['command_sha256']!=proof['command_sha256'] or record['input_sha256']!=self.meta['native_sha256']:
            raise ValueError('record mismatch')
        self.start=inputs[0]
        self.real=inputs[5]
        self.next_frame=0.
        self.last=time.monotonic()
        with patch.object(dyn,'mj',self):
            sim=dyn.simulate(self.models[self.profile],*hist[:5],parameters=self.cfg['effective_parameters'])
        # Compare at all native sample times, with no recorded state injected into physics.
        from study import compare
        scores,_=compare(self.meta,self.window['anchor'],self.real,sim)
        if scores!=record['metrics']:
            raise ValueError('different simulation from offline results')
        print(f'{self.case} {self.profile}  {len(sim["t_ns"])} steps  verified',flush=True)

    def run(self):
        try:
            if self.args.check:
                for self.case in ['A1','A2','A3']:
                    for self.profile in self.models:
                        self.simulate()
            else:
                while True:
                    try:
                        self.simulate()
                    except Restart:
                        continue
        except Quit:
            pass
        finally:
            self.context.free()
            glfw.destroy_window(self.win)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default=SOURCE,type=Path)
    parser.add_argument('--case',choices=['A1','A2','A3'],default='A2')
    parser.add_argument('--profile',choices=MODES,default='inertia')
    parser.add_argument('--speed',type=float,choices=SPEED,default=1.)
    parser.add_argument('--check',action='store_true',help='check all models in a hidden OpenGL window')
    args=parser.parse_args()
    if not glfw.init():
        raise SystemExit('A graphical desktop is required')
    try:
        Viewer(args).run()
    finally:
        glfw.terminate()

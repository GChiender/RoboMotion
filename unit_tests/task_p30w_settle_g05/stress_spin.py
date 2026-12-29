"""Original uncapped rate stimulus for stress measurement only. No operation on a robot."""
import numpy as np
from core_v03.controller import DT, YAW_CAP, SIDE, FORE, Q_STAND, MID, TRACK, ROLL, TURNS, _smooth
from core_v03.settling import hip_reference
from core_v03.continuous import project_calf
from reverse import brake_arc,yaw_rate,SLEW,DELAY
from settle import Transfer, ROOM
from suspension import balance

def differential(u,v):
    # Equal intervention on each side, no change to mean translation.
    w=u[12:,1]
    diff=SIDE*TRACK*ROLL*v
    w+=np.sign(diff)*np.minimum(abs(diff),max(0.,np.min(ROOM-np.sign(diff)*w)))

class Stress(Transfer):
    delay_cycles=1.
    pitch=True
    guard='left'
    right_only=False
    active_gain=1.8
    viscous=6.
    def reset(self):
        super().reset()
        self.motion_ticks=0
        self.energy=0.
        self.stand_brake=False
        self.stationary=False
        self.measure_prior=0.
        self.heading_command=0.
        self.arm_left=False
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        z=command[2]
        pure=mode=='walk' and not any(command[:2]) and not any(self.velocity[:2])
        if any(command) or mode!='stand':self.stand_brake=False
        elif self.motion_ticks:self.stand_brake=True
        if not pure or abs(z)<=MID or z*self.heading_command<0:self.motion_ticks=0
        if self.gap and pure and z>MID and self.previous_request>MID:self.arm_left=True
        resume=(self.gap and pure and abs(z)>MID and z*self.previous_request>0 and abs(self.previous_request)>MID and z*self.velocity[2]>0
                and abs(self.velocity[2])>=YAW_CAP-4*SLEW*DT-1e-9 and self.anchor and not self.quiet_frames)
        if resume and (z<0 or not self.right_only):
            # Preserve the actually observed clock and brake state. External
            # zeros and their actuator queue remain untouched.
            self.motion_ticks=1
            self.energy=0.
            self.gap=0
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.motion_ticks:
            rate=yaw_rate(omega,gravity)
            if self.motion_ticks>1:
                self.energy+=DT*(self.heading_command-.5*(self.measure_prior+rate))-DELAY*(rate-self.measure_prior)
            self.measure_prior=rate
            self.heading_command=z
            t=self.motion_ticks*DT*TURNS[int(np.sign(z))][0]
            self.motion_ticks+=1
            speed=self.velocity[2]
            share=_smooth(t-self.delay_cycles)*_smooth((abs(speed)-MID)/(YAW_CAP-MID))
            differential(u,-self.active_gain*share*(self.energy-brake_arc(speed)))
        if self.stand_brake:
            differential(u,self.viscous*omega[2])
            if self.pitch:u[4:12,0]=project_calf(u[4:12],q[4:12],dq[4:12])
        if self.guard=='all' or self.guard=='left' and self.arm_left or self.guard=='tail' and self.stand_brake:
            u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
        if self.arm_left and (command[2]<0 or (not any(command)and not self.blend)):self.arm_left=False
        return u
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        if self.edge:self.stationary=self.active and not self.ramped and abs(self.velocity[2])<1e-8
        old=self.velocity[2]
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if mode=='walk' and self.velocity[2]<-2*MID and self.spin_mix==1. and not self.combined:
            speed=abs(self.velocity[2])
            a=self.anchor or abs(old)
            braking=not command[2] and a>MID
            ratio=(1.-_smooth((a-MID)/(YAW_CAP-MID))*(1.-speed/a)) if braking else min(1.,self.scale+.08)
            if braking or self.motion_ticks and ratio<1.:
                share=_smooth((speed-2*MID)/(YAW_CAP-3*DT*SLEW-2*MID))
                correction=share*(1./ratio-1.)
                u[:12,0]+=correction*(u[:12,0]-Q_STAND[:12])
                u[12:,1]*=1.+correction
        if self.active and self.stationary:
            balance(u,omega,gravity,q,dq,'tick',1.-_smooth(self.age-1.))
        return u

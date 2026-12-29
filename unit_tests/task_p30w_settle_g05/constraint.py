"""Ablate the gyro preview, braking envelope and hip impedance projection."""
import sys
import numpy as np
from measure import ROOT,tl,rows,Profile,Plan,angle,AimPlan
from predict import compare,subset
from core_v03.controller import LOW,MID,DT,FORE,Q_STAND,_smooth
from core_v03.settling import hip_reference
from reverse import SLEW,brake_arc

class Cap(Profile):
    form='interval'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.braking and command[2] and self.form!='none':
            row=u[:4]
            old=row[:,0].copy()
            kp,kd,limit=row[:,3:].T
            speed=dq[:4]
            pos=q[:4]+.006*speed
            tau=row[:,2]+kp*(old-pos)+kd*(row[:,1]-speed)
            if self.form=='interval' or self.form=='lead' and np.any(abs(tau)>limit*DT/(DT+.006)):
                row[:,0]=hip_reference(row,q[:4],speed)
            if self.form=='center':
                cap=limit*DT/(DT+.006)
                row[:,0]+=(np.clip(tau,-cap,cap)-tau)/kp
            if self.form=='relax':
                row[:,0]+=self.weight*(Q_STAND[:4]-row[:,0])
            if self.form=='exit':
                row[:,0]+=_smooth((MID-abs(self.velocity[2]))/(MID-LOW))*(Q_STAND[:4]-row[:,0])
        return u

class Envelope(AimPlan):
    rule='normal'
    def next(self,omega,gravity,*,cancel=False):
        x=super().next(omega,gravity,cancel=cancel)
        if not x:return 0.
        left=self.sign*(self.target-self.angle)
        v=max(0.,self.last*self.sign)
        old=getattr(self,'old_rate',0.)
        if self.rule=='square':
            brake=max(0.,(v*v-LOW*LOW)/(2*SLEW))
        elif self.rule=='slope':
            brake=(self.horizon/2)*max(0.,v-LOW)
        elif self.rule=='mean':
            brake=brake_arc(.5*(v+old))
        elif self.rule=='slew':
            v=old+np.clip(v-old,-SLEW*DT,SLEW*DT)
            brake=brake_arc(v)
        else:
            brake=brake_arc(v)
        self.old_rate=v
        x=np.clip((left-brake)/self.horizon,self.terminal,self.ceiling)
        before=getattr(self,'before',self.ceiling)
        if self.rule=='monotone':x=min(before,x)
        if self.rule=='release':
            if left<=self.residual+v*DT/2:
                self.ticks-=1
                self.status='released'
                return 0.
        if self.rule=='damped':x=min(x,before+DT*SLEW)
        self.before=x
        return self.sign*x

def one(job):
    s,k=job;Cap.form,Envelope.rule=s.split('-')
    try:return dict(law=s,**angle(k,Cap,Envelope))
    except (ValueError,AssertionError,KeyError) as e:print(s,k,repr(e),flush=True);return None

def flagged():
    bad=rows(ROOT/'torque1/limiting.csv')
    return [(r['mode'],float(r['mu']),float(r['r']),int(r['n']),int(r['m']))for r in bad]

if __name__=='__main__':
    names=['none-normal','center-normal','interval-normal','lead-normal','relax-normal','exit-normal','interval-release','interval-monotone','interval-damped','interval-square','interval-mean','interval-slope','interval-slew']
    compare(ROOT/sys.argv[1],names,flagged()+subset()[::4],one,16)

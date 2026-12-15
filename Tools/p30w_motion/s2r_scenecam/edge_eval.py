"""Forensics only. Does not feed either classifier output back to the controller."""
import numpy as np
from PIL import Image
from s2r_jointloop.sight import interpret
from s2r_visibility.edges import quick
from s2r_blind.observe import classify


def diagnose(rgb):
    if rgb.shape!=(54,96,3) or rgb.dtype!=np.uint8:raise ValueError('image')
    im=Image.fromarray(rgb)
    raw=interpret(im)
    prior=quick(im,raw)
    vote=classify(im,raw)
    six=[];full=[];spread=[]
    for a in (0,84):
        x=rgb[:,a:a+12].astype(int)
        six.append(int((abs(x[[6,14,22]]-x[[47,39,31]]).max(axis=(0,2))<=18).sum()))
        amp=np.ptp(x,axis=0).max(1)
        full.append(int((amp<=18).sum()))
        spread.append(int(np.median(amp)))
    if any(a>b for a,b in zip(full,six)) or vote!=(prior or (2 if max(six)>=10 else 0)):
        raise ValueError('inconsistent detector')
    reason='raw2' if raw==2 else 'quick' if prior==2 else 'six' if vote==2 else 'alarm' if vote else 'clear'
    return dict(raw=raw,quick=prior,vote=vote,reason=reason,offline=prior or (2 if max(full)>=10 else 0),
                six_l=six[0],six_r=six[1],full_l=full[0],full_r=full[1],span_l=spread[0],span_r=spread[1])


def link(t,spans):
    for a,b,_ in spans:
        if t==a:return 'start'
        if a<t<b:return 'during'
    return 'unlinked'


def controls():
    im=np.full((54,96,3),100,np.uint8)
    im[27:]=160
    out=[]
    for case in ['clear','dark','black_edge','uniform','symmetric','pattern_cover','marker']:
        x=im.copy()
        if case=='dark':x[:]=0
        if case=='black_edge':x[:,:12]=0
        if case=='uniform':x[:,:12]=100
        if case in ('symmetric','pattern_cover'):
            x[:,:12]=125
            x[25:29,:12]=175
        if case=='marker':
            x[:,:12]=100
            x[20:26,40:48]=[215,49,31]
        out.append(dict(case=case,**diagnose(x)))
    return out

"""Synthetic marker cameras. The classifier receives only RGB pixels, never occupancy."""
from math import cos,sin,tan,radians,remainder,pi
import numpy as np
from PIL import Image,ImageDraw

W,H=96,54
F=W/(2*tan(radians(59)))


def marker(origin,age):
    if origin is None or age<0 or age>=2200:return None
    x,y,h=origin
    across=(age-1100)*.00085
    return x+1.16*cos(h)-across*sin(h),y+1.16*sin(h)+across*cos(h)


def coords(pose,point):
    x,y,h=pose
    dx,dy=point[0]-x,point[1]-y
    return dx*cos(h)+dy*sin(h),dy*cos(h)-dx*sin(h)


def observe(pose,point):
    """Independent simulated short-range corridor return, including the sensor blind side."""
    if point is None:return True
    a,b=coords(pose,point)
    return not (-.4<=round(a,2)<=1.9 and abs(round(b,2))<=.84)


def image(pose,point,cam,dark):
    # A cropped RGB field with a high-visibility moving placard at camera height.
    if dark:return Image.new('RGB',(W,H),(12,15,20))
    im=Image.new('RGB',(W,H),(116,128,143))
    brush=ImageDraw.Draw(im)
    brush.rectangle((0,H//2,W,H),fill=(80,92,96))
    if point is not None:
        a,b=coords(pose,point)
        sign=1-2*cam
        z=a*sign-.30
        if z>.10:
            cx=W/2-sign*F*b/z
            w,h=F*.14/z,F*.23/z
            brush.rectangle((cx-w,H/2-h,cx+w,H/2+h),fill=(214,48,30))
    return im


def interpret(frame):
    if frame is None or frame.size!=(W,H) or frame.mode!='RGB':return 2
    red=frame.getchannel('R').histogram()
    if sum(red[45:])<W*H//3:return 2
    if not sum(red[165:]):return 0
    r,g,b=np.asarray(frame).transpose(2,0,1)
    return int(np.count_nonzero((r>165)&(g<94)&(b<94))>=9)


def packet(origin,start,t,pose,old,c,seed):
    age=t-4*c-start if origin is not None else -1
    at=(*[a+.8*(b-a) for a,b in zip(old[:2],pose[:2])],old[2]+.8*remainder(pose[2]-old[2],2*pi)) if c else pose
    im=image(at,marker(origin,age),c,600<=age<1000)
    lag=seed.randint(4,59)
    return interpret(im),lag,im

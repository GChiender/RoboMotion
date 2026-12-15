"""Offline synthetic station fixtures. Classifier accepts only the current RGB image."""
import random

import numpy as np
from PIL import Image,ImageDraw
from patrol30.mission import panel as original, classify as original_vote

VARIANTS=('clean','dim','cover','partial','damage','decoy','clutter','conflict','stuck')
STATES=('normal','alarm')


def make(state,seed,variant='clean',station=1,held=False):
    """Return a label-free PIL frame. The renderer never calls or controls the classifier."""
    if (state not in STATES or type(seed) is not int or variant not in VARIANTS or
            type(station) is not int or station not in (1,2,3) or type(held) is not bool):
        raise ValueError('panel configuration')
    image=original('normal' if variant=='stuck' else state,seed)
    if variant=='conflict':
        image.paste(original('alarm',seed).crop((96,0,192,116)),(96,0))
        image.paste(original('normal',seed).crop((0,0,96,116)),(0,0))
    base=random.Random(seed)
    dx,dy=base.randint(-7,7),base.randint(-4,4)
    jitter=random.Random(seed*29+station*433+31)
    if held:
        ux=jitter.choice((-1,1))*jitter.randint(9,14)
        uy=jitter.choice((-1,1))*jitter.randint(6,9)
        shifted=Image.new('RGB',image.size,(26,39,50))
        shifted.paste(image,(ux-dx,uy-dy))
        image,dx,dy=shifted,ux,uy
    x=96+dx
    y=56+dy
    rng=random.Random(seed*41+station*733)
    draw=ImageDraw.Draw(image)
    if variant=='dim':
        gain=rng.uniform(.29,.72)
        image=Image.fromarray(np.rint(np.asarray(image)*gain).astype(np.uint8))
    if variant in ('cover','decoy'):
        draw.rectangle((x-70,y-30,x+70,y+30),fill=(67,67,67))
        if variant=='decoy':
            xx=x+rng.choice((-55,55))
            draw.ellipse((xx-17,y-12,xx+17,y+22),fill=(12,229,86))
    if variant=='partial':
        xx=x+rng.choice((-37,37))
        draw.rectangle((xx-24,y-25,xx+24,y+25),fill=(70,71,72))
    if variant=='damage':
        k=y+rng.randint(-7,7)
        draw.rectangle((0,k-4,191,k+3),fill=(0,0,0))
    if variant=='clutter':
        color=rng.choice(((239,24,21),(13,240,81),(72,84,171)))
        draw.rectangle((x-12,y+24,x+12,y+34),fill=color)
    return image


def baseline(image):
    if not isinstance(image,Image.Image) or image.mode!='RGB' or image.size!=(192,116):
        return 'unknown'
    return original_vote(image)


def classify(image):
    tag=baseline(image)
    if tag!='normal':return tag
    pixels=np.asarray(image,dtype=np.int16)
    r,g,b=pixels.transpose(2,0,1)
    plate=(r>48)&(g-r>=3)&(g-r<=22)&(b>=g)&(b-g<=6)
    cx=np.flatnonzero(plate.sum(axis=0)>=25)
    cy=np.flatnonzero(plate.sum(axis=1)>=40)
    if not len(cx) or not len(cy) or not 151<=cx[-1]-cx[0]+1<=157 or not 88<=cy[-1]-cy[0]+1<=94:
        return 'unknown'
    x=(cx[0]+cx[-1])//2
    y=(cy[0]+cy[-1])//2-2
    if not 80<=x<=112 or not 45<=y<=67:return 'unknown'
    yy,xx=np.ogrid[:116,:192]
    left=(xx-x+37)**2+(yy-y)**2
    green=(g>81)&(g>1.6*r)&(g>1.35*b)
    if green[left<=16**2].mean()<.80:return 'unknown'
    right=(xx-x-37)**2+(yy-y)**2
    off=(r>=10)&(b<=80)&(g-r>=3)&(b>=g)&(b-g<=9)
    if off[right<=16**2].mean()<.80:return 'unknown'
    level=float(np.median(b[plate]))
    rim=(r>=3)&(b<=.25*level)&(r<g)&(g<b)
    for d in (left,right):
        if rim[(20**2<=d)&(d<=22**2)].mean()<.95:return 'unknown'
    return tag

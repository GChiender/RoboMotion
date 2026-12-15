"""Opaque plane material controls: nonuniform shades, curvatures and horizontal bands."""
from .edge_mask import place
from .edge import cover
from .edge_guard import guard
from .edge_sweep import *

def material(x,name,width):
    if name in ('black','grey','stripe','ramp'):return cover(x,name,width)
    y,m=cover(x,'black',width)
    v,u=np.indices((54,96))
    f,k,_=scene.LENS[0]
    a=(v-26.5)/f
    b=(u-47.5)/f
    z=50*a/(1+k*(a*a+b*b)) # vertical position on the 50 mm plane, in mm
    r=z[m,None]
    if name=='colour':mat=[80,120,155]+r*[1.5,1.2,-1.8]
    elif name=='bow':mat=120+2*r+.04*r*r
    elif name=='gradient_stripe':mat=120+2*r+48*(np.abs(r)<2.5)
    else:raise ValueError('unknown panel')
    y[m]=np.rint(mat).astype(np.uint8)
    return y,m

def run(out):
    rows=[]
    q,doc,rgb,clock=load(roster()[9])
    layout=bank()['maps']['K610']
    for ms in TIMES:
        pose=sample(q,ms,0)
        center,gap=place(pose,layout)
        for power in (1.25,1.5):
            room=scene.Room(layout,power)
            empty=room.frame(pose,0)
            marked=room.frame(pose,0,center)
            for name in ('black','grey','stripe','ramp','colour','bow','gradient_stripe'):
                for width in (6,8,9,10,11,12,13,14,16,18):
                    x,m=material(marked,name,width)
                    blank,mask=material(empty,name,width)
                    require(np.array_equal(m,mask) and np.array_equal(x[m],blank[m]),'opaque')
                    visible=int((x!=blank).any(axis=2).sum())
                    raw,old=vote(x)
                    candidate=guard(Image.fromarray(x),raw)
                    require(candidate==old or (candidate==2 and old==0),'monotone veto')
                    rows.append(dict(ms=ms,light=power,material=name,width=width,pixels=visible,
                        hidden=int(not visible),raw=raw,old=old,candidate=candidate,
                        old_miss=int(old==0),new_miss=int(candidate==0),digest=sha256(x.tobytes()).hexdigest()))
    table(out/'挡片否决.csv',rows)
    print('MATCH occlusion stress',len(rows))

if __name__=='__main__':run(Path(sys.argv[1]))

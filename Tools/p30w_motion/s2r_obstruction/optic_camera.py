"""Synthetic first-station projector and a level, forward video2 camera. SI units."""
import math
import numpy as np

# Varying 640x360 optical recordings, s2r_scenecam/intrinsic/正式/视场.csv video2,mount,all.
F640 = 390.3424224392378
K = .10853026421074581
MOUNT_DEGREES = (-.09939241411012842,1.2950658903824164,.4489357159762777)
OFFSET = .42  # inherited front offset from s2r_lighting.scene
HEIGHT = .60
STANDOFF = .925
WIDTH,HEIGHT_PX = 192,108
SIGNALS = ('closed','open','missing','occluded','solid','partial')


def _ray_grid():
    """Division model in the same convention as s2r_reserve.cam_math."""
    v,u = np.indices((HEIGHT_PX,WIDTH),dtype=float)
    i = (u-(WIDTH-1)/2)/(F640*WIDTH/640)
    j = (v-(HEIGHT_PX-1)/2)/(F640*WIDTH/640)
    x,y,z = np.deg2rad(MOUNT_DEGREES)
    skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    a = math.sqrt(x*x+y*y+z*z)
    rotation = np.eye(3)+math.sin(a)/a*skew+(1-math.cos(a))/a**2*(skew@skew)
    base = np.stack((i,j,1+K*(i*i+j*j)),axis=-1) @ rotation
    return base[:,:,2],-base[:,:,0],-base[:,:,1],1/(1+.12*(i*i+j*j))


DX,DY,DZ,GAIN = _ray_grid()


def _safe(v):
    return np.where(abs(v)<1e-10,1e-10,v)


def _backdrop(geometry,x,y,dx,dy):
    """First positive ray hit at a wall, floor, ceiling or opaque cabinet."""
    w,h = geometry['size']
    if not (0<x<w and 0<y<h):
        raise ValueError('camera outside room')
    fx,fy,fz = 1/_safe(dx),1/_safe(dy),1/_safe(DZ)
    tx = (np.where(dx>0,w,0.)-x)*fx
    ty = (np.where(dy>0,h,0.)-y)*fy
    tz = (np.where(DZ>0,3.6,0.)-HEIGHT)*fz
    depth = np.minimum(np.minimum(tx,ty),tz)
    surface = np.where(tz<=depth,np.where(DZ>0,2,1),0)
    for n,(a,b,c,d,top) in enumerate(geometry['boxes']):
        ax,bx = (a-x)*fx,(c-x)*fx
        ay,by = (b-y)*fy,(d-y)*fy
        az,bz = -HEIGHT*fz,(top-HEIGHT)*fz
        near = np.maximum(np.maximum(np.minimum(ax,bx),np.minimum(ay,by)),np.minimum(az,bz))
        far = np.minimum(np.minimum(np.maximum(ax,bx),np.maximum(ay,by)),np.maximum(az,bz))
        hit = (near>0)&(near<depth)&(near<=far)
        depth[hit] = near[hit]
        surface[hit] = 3+n%3
    palette = np.array([(174,194,210),(83,107,130),(221,229,236),
                        (78,118,147),(144,131,116),(77,141,129)])
    rgb = palette[surface]
    # Surface texture anchored in the room, independent of the sign's colour.
    u,v,z = x+depth*dx,y+depth*dy,HEIGHT+depth*DZ
    seams = ((u+v)%1<.032)|(z%.7<.013)
    rgb[seams] = (65,80,96)
    return depth,rgb


def _panel(rgb,depth,dx,dy,x,y,leg,signal):
    approach,target = np.asarray(leg[-2:],dtype=float)
    length = math.dist(approach,target)
    if length<1e-6 or not np.isfinite((approach,target)).all():
        raise ValueError('invalid station')
    nx,ny = (target-approach)/length
    cx,cy = target+[nx*STANDOFF,ny*STANDOFF]
    plane = (cx-x)*nx+(cy-y)*ny
    if plane<=0 or signal=='missing':
        return
    dot = _safe(nx*dx+ny*dy)
    distance = plane/dot
    across = ny*(x+distance*dx-cx)-nx*(y+distance*dy-cy)
    up = distance*DZ
    seen = (distance>0)&(distance<depth)&(abs(across)<.30)&(abs(up)<.094)
    rgb[seen] = (33,38,41)
    # Three identical squares span 0.56 m to allow lateral misalignment.
    for center in (-.20,0.,.20):
        u,v = abs(across-center),abs(up)
        field = seen&(u<.080)&(v<.080)
        closed = signal in ('closed','occluded')
        rgb[field] = (225,28,25) if closed else (16,211,46)
        if signal!='solid':
            bar = (u<.055)&(v<.017) if closed else (u<.017)&(v<.055)
            rgb[field&bar] = (245,245,245)
    if signal in ('occluded','partial'):
        # A near dark strip on a separate plane 3 cm ahead of the virtual sign.
        near = (plane-.03)/dot
        side = ny*(x+near*dx-cx)-nx*(y+near*dy-cy)
        half = .14 if signal=='occluded' else .046
        rgb[(near>0)&(near<depth)&(abs(near*DZ)<half)&(abs(side)<.35)] = (65,79,86)


def render(geometry,normal_leg,pose,signal):
    """Render uint8 RGB at the supplied world x,y,yaw. No detector or control inputs."""
    if (signal not in SIGNALS or len(pose)!=3 or not np.isfinite(pose).all()
            or not np.isfinite(geometry['boxes']).all() or not np.isfinite(geometry['size']).all()):
        raise ValueError('invalid camera input')
    x,y,yaw = pose
    c,s = math.cos(yaw),math.sin(yaw)
    x,y = x+OFFSET*c,y+OFFSET*s
    dx,dy = c*DX-s*DY,s*DX+c*DY
    depth,rgb = _backdrop(geometry,x,y,dx,dy)
    _panel(rgb,depth,dx,dy,x,y,normal_leg,signal)
    return np.rint(rgb*GAIN[:,:,None]).astype(np.uint8)

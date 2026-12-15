"""A controlled occultation at frozen exposures. No control or network path."""
import numpy as np
from .edge_sweep import TIMES,SRC,BASE,sha,sha256,load,scene,table,roster,require,diagnose,bank,sample,Path,sys
from .edge import cover

def place(q,layout):
    a,b,c,d=q[3:]
    F=np.r_[1-2*(c*c+d*d),2*(b*c+a*d)]
    R=np.r_[2*(a*d-b*c),-(1-2*(b*b+d*d))]
    optical=q[:2]+.42*F+.24*np.r_[b*d+a*c,c*d-a*b]
    # Synthetic red cylinder, radius .14 m, .32-.78 m above the graded floor.
    # Offset from lens in the horizontal projection of its own F/R basis.
    z=.50
    xy=optical+z*F+(z*.77+.075)*R
    require(np.all(xy>.14) and np.all(xy<np.array(layout['size'])-.14),'outside map')
    gaps=[np.linalg.norm(xy-np.clip(xy,[l,b],[r,u]))-.14 for l,b,r,u,_ in layout['boxes']]
    require(min(gaps)>0,'cylinder intersects box')
    return xy,float(min(gaps))

def exposures(q,layout,stamp,real):
    pose=sample(q,stamp,0)
    center,gap=place(pose,layout)
    unlit=scene.Room(layout,0).frame(pose,0)
    strip=(unlit[:,84:]==[232,180,81]).all(axis=2)
    coords=np.flatnonzero(strip.any(axis=1))
    require(len(coords)>0 and coords.min()>22 and coords.max()<31,'expected mid strip')
    counter=[]
    lamp=[]
    for power in (.5,.75,1.,1.25,1.5,1.75,2.,2.5,3.):
        camera=scene.Room(layout,power)
        empty=camera.frame(pose,0)
        marked=camera.frame(pose,0,center)
        if power==1.25:require(np.array_equal(empty,real),'not the original pixels')
        target=np.any(marked!=empty,axis=2)
        require(target.any() and not target[:,:84].any(),'right edge marker')
        for kind,x in [('empty',empty),('marker',marked)]:
            diag=diagnose(x)
            lamp.append(dict(ms=stamp,light=power,kind=kind,x_m=float(center[0]),y_m=float(center[1]),
                cabinet_gap_m=gap,yellow_min=int(coords.min()),yellow_max=int(coords.max()),yellow=int(strip.sum()),
                marker_pixels=int(target.sum()),**diag,digest=sha256(x.tobytes()).hexdigest()))
        if power not in (1.25,1.5):continue
        require(diagnose(marked)['vote']==1,'marker not seen with clean lens')
        for width in (6,8,9,10,11,12,13,14,16,18):
            for material in ('black','grey','stripe','ramp'):
                x,m=cover(marked,material,width)
                blank,m0=cover(empty,material,width)
                before=np.count_nonzero(target)
                after=np.count_nonzero(np.any(x!=blank,axis=2))
                require(np.array_equal(m,m0) and m.sum()==width*54 and after==int((target&~m).sum()),'visibility')
                info=diagnose(x)
                counter.append(dict(ms=stamp,light=power,width=width,material=material,
                   visible_before=before,visible_after=after,hidden=int(after==0),lost=int(info['vote']==0),
                   relaxed_lost=int(info['offline']==0),**info,digest=sha256(x.tobytes()).hexdigest()))
    return lamp,counter

def task(row):
    q,doc,rgb,clock=load(row)
    p=SRC/row['path']
    require(row['site']=='K610' and np.array_equal(clock[clock[:,3]==2,0],TIMES),'exposures')
    layout=bank()['maps'][row['site']]
    controls=[]
    lamp=[]
    masks=[]
    for t in TIMES:
        a,b=exposures(q,layout,t,rgb[t//50])
        lamp.extend(a)
        masks.extend(b)
    with np.load(p) as z,np.load(p.parent.parent/'async.npz') as f:
        ob=z['observations'];req=z['requested'];cmd=z['command'];plant=z['plant']
        start,stop,clean=doc['restarts'][1]
        require((start,stop)==(129400,133600),'stop interval')
        for t in range(start-200,stop+201,20):
            i=t//20
            serial=int(ob[i,15])
            x=f['capture'][serial]
            arrival=float(x[3])/1e6
            require(ob[i,0]==t and x[0]==serial and arrival<=t and x[4]==ob[i,13],'delivery')
            if start<=t<stop:
                require(not ob[i,17] and not req[i].any(),'lost stop')
            controls.append(dict(ms=t,capture_ms=int(x[1]),ready_ms=arrival,front=int(ob[i,13]),rear=int(ob[i,14]),
                serial=serial,permitted=int(ob[i,17]),request_yaw=float(req[i,2]),cmd_yaw=float(cmd[i,2]),
                sim_yaw=float(plant[i,12]),cmd_xy=float(np.linalg.norm(cmd[i,:2])),
                sim_xy=float(np.linalg.norm(plant[i,7:9])),clear=int(ob[i,10]),in_hold=int(start<=t<stop)))
    unknown=[r for r in controls if r['front']==2]
    require(len(unknown)==15 and min(x['ms'] for x in unknown)==start and
            sorted({r['capture_ms'] for r in unknown})==list(TIMES),'affected intervals')
    return lamp,masks,controls

def main(out):
    out.mkdir()
    lamp,masks,control=task(roster()[9])
    table(out/'边缘光照.csv',lamp)
    table(out/'遮挡.csv',masks)
    table(out/'控制.csv',control)
    print('MATCH occultations',len(lamp),len(masks),len(control))

if __name__=='__main__':main(Path(sys.argv[1]))

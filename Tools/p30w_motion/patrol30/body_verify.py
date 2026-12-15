"""Cross-check stops from full 50 Hz simulated state, independent of online success flags."""
from pathlib import Path
import hashlib,json,sys,csv,collections,math
import numpy as np
import mujoco as mj
from patrol30.scenes import scenes
from patrol30.route import path

def inspect(root,mode):
    data=json.loads((root/'metrics.json').read_text())
    logs=[];summary=[];misses=collections.Counter()
    assert len(data['rows'])==30
    for room,r in zip(scenes(),data['rows']):
        name=room['id']
        assert name==r['id'] and json.loads((root/(name+'.json')).read_text())==r
        for ext,key in [('.xml','xml_sha256'),('.npz','trajectory_sha256')]:
            assert hashlib.sha256((root/(name+ext)).read_bytes()).hexdigest()==r[key]
        model=mj.MjModel.from_xml_path(str(root/(name+'.xml')))
        assert model.ngeom==40+len(room['boxes'])
        np.testing.assert_allclose(model.qpos0[:2],room['start'])
        for i,(x,y,u,v,h) in enumerate(room['boxes']):
            g=model.geom(f'room_{4+i}')
            np.testing.assert_allclose(g.pos,[(x+u)*.5,(y+v)*.5,h*.5])
            np.testing.assert_allclose(g.size,[(u-x)*.5,(v-y)*.5,h*.5])
        with np.load(root/(name+'.npz')) as a:
            assert a['q'].shape==a['dq'].shape==a['tau_end'].shape==(r['samples'],16)
            assert a['mit'].shape==(r['samples'],16,6)
            for k in a.files:
                if k!='names':assert np.isfinite(a[k]).all()
            v=a['linear_world'];w=a['angular_body'];xy=a['xyz'][:,:2];q=a['quat_wxyz'];t=a['t_s']
            route=a['route'];target=a['requested_se2']
            assert np.max(a['slew_se2'][:,0])<=.200001
            np.testing.assert_allclose(t[:-1],np.arange(1,len(t))*.02,atol=1e-6)
            if mode=='full':
                with np.load(root.parent/(name+'.npz')) as b:
                    for field in ['xyz','q','dq','mit','quat_wxyz','tau_end','slew_se2']:
                        np.testing.assert_array_equal(b[field],a[field][:len(b[field])])
        visits=room['points']+[room['start']] if mode!='single' else room['points'][:1]
        line=[room['start']];ids=[]
        for dest in visits:
            line.extend(path(room,line[-1],dest)[1:]);ids.append(len(line)-1)
        np.testing.assert_allclose(route,line)
        observed=r.get('stops',[dict(end_step=len(t)-1,start_step=len(t)-100)])
        valid=r['status']=='stop_window' and r['collision'] is None and len(observed)==len(visits)
        heading_valid=valid
        for j,(k,stop) in enumerate(zip(ids,observed)):
            end=stop['end_step'];start=stop['start_step']
            assert end-start==99 and not np.any(target[start:end+1])
            ex=xy[end]-route[k]
            velocity=float(np.linalg.norm(v[end-24:end+1,:2],axis=1).max())
            omega=float(abs(w[end-24:end+1,2]).max())
            error=float(np.linalg.norm(ex))
            if mode!='single':
                np.testing.assert_allclose([error,velocity,omega,t[end]],[stop['error_m'],stop['speed_mps'],stop['yaw_rps'],stop['done_s']],atol=1e-6)
            a,b,c,d=q[end]
            yaw=math.atan2(2*(d*a+b*c),a*a+b*b-c*c-d*d)
            dx,dy=route[k]-route[k-1]
            heading=math.degrees(math.remainder(yaw-math.atan2(dy,dx),2*math.pi))
            if mode=='precise':assert abs(stop['heading_error_deg']-heading)<1e-6
            flags=dict(distance=error>.08,speed=velocity>=.01,omega=omega>=.05)
            ok=not any(flags.values());valid=valid and ok
            flags['heading']=abs(heading)>5
            heading_valid=heading_valid and not any(flags.values())
            reasons=[k for k,v in flags.items() if v];misses.update(reasons)
            logs.append(dict(scene=name,station=j+1,start_s=round(start*.02,3),done_s=round((end+1)*.02,3),error_m=error,
                yaw_error_deg=heading,max_speed_mps=velocity,max_yaw_rps=omega,arrival=ok,oriented=not reasons,
                dx_stop_m=float(np.linalg.norm(xy[start-1]-xy[end])),reasons='|'.join(reasons)))
        summary.append(dict(id=name,status=r['status'],visits=len(observed),arrival=valid,oriented=heading_valid))
    report=dict(role=mode,total=len(summary),stations=len(logs),arrival=sum(int(x['arrival']) for x in summary),
        oriented=sum(int(x['oriented']) for x in summary),stations_ok=sum(int(x['arrival']) for x in logs),
        stations_oriented=sum(int(x['oriented']) for x in logs),reasons=dict(misses),
        status=dict(collections.Counter(x['status'] for x in summary)),
        length_m=sum(x['actual_path_m'] for x in data['rows']),seconds=sum(x['sim_s'] for x in data['rows']),
        samples=sum(x['samples'] for x in data['rows']),peak_tilt=max(x['peak_tilt_deg'] for x in data['rows']),
        stats={k:dict(mean=float(np.mean(a)),median=float(np.median(a)),max=float(max(a)))
               for k in ['error_m','yaw_error_deg','max_speed_mps','max_yaw_rps','dx_stop_m']
               for a in [[abs(x[k]) for x in logs]]})
    print(json.dumps(report),flush=True)
    with (root/'audit.json').open('x') as f:json.dump(dict(**report,rows=summary),f,indent=2)
    with (root/'stops.csv').open('x',newline='',encoding='utf-8-sig') as f:
        table=csv.DictWriter(f,fieldnames=list(logs[0]))
        table.writeheader();table.writerows(logs)
if __name__=='__main__':inspect(Path(sys.argv[1]),sys.argv[2])

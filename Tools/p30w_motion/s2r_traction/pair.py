"""Cross the frozen velocity observers with the frozen contact model. Audit room receipts."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys,json
import numpy as np
from patrol30.body import heading
from patrol30.mission import wrap
from .grid import require,sha,write,csv_out,body,plant,W,cached,TRAIN,CHECK,windows


def matched(a,b):
    require(len(a) and np.array_equal(a,b) and np.all(np.diff(a)>0),'unaligned')
    return len(a)


def receipt(a,p,h):
    require(a.shape==(25,45) and np.isfinite(a).all(),'missing or invalid window')
    d=np.linalg.norm(a[:,:2]-p,axis=1)
    angle=np.degrees([abs(wrap(h-heading(q))) for q in a])
    speed=np.linalg.norm(a[:,7:9],axis=1)
    rate=abs(a[:,12])
    values=[float(max(q)) for q in (d,angle,speed,rate)]
    return dict(m=values[0],deg=values[1],m_s=values[2],rad_s=values[3],
                pass_window=all(x<=limit for x,limit in zip(values,[.08,5.,.01,.05])))


def audit(rooms):
    rows=[]
    for result in json.loads((rooms/'results.json').read_text()):
        sid=result['id']
        p=rooms/result['model']
        path=p/(sid+'.npz')
        require(sha(path)==result['sha256'],'broken trace')
        log=json.loads((p/(sid+'_events.json')).read_text())
        with np.load(path) as f:
            v=f['plant']
            require(f['mit'].shape==(len(v),16,6) and np.isfinite(f['mit']).all(),'mit')
            r=f['requested']
        ev=log['events']
        t=result['trigger_ms']
        require([e['ms'] for e in ev]==list(range(0,len(v)*20+1,200)),'clock')
        require(not np.any(r[t//20:(t+4200)//20]),'early motion request')
        require(sum(e['truth'] for e in ev)==11 and
                not any(e['permit'] for e in ev if t<=e['ms']<t+4200),'early permit')
        release=next(e for e in ev if e['ms']>=t+2200 and e['permit'])
        for e in ev[release['ms']//200-10:release['ms']//200+1]:
            s=e['signal']
            require(s['visible'] and not s['person'] and s['clearance_confirmed'],'clearance gap')
        replies=log['feedback']
        require(len(replies)==len({r['id'] for r in replies})==result['actions'] and
                [r['index'] for r in replies]==list(range(len(log['tasks']))),'sequence')
        for r in replies:
            j=r['ms']//20
            i,p,h,inspect=log['tasks'][r['index']]
            row=receipt(v[j-25:j],p,h)
            np.testing.assert_allclose([row['m_s'],row['rad_s']],[r['velocity'],r['omega']],rtol=1e-9)
            require(r['accepted'] and ev[j//10]['done'],'missing confirmation')
            rows.append(dict(model=result['model'],layout=sid,action=r['index'],inspection=inspect,ms=r['ms'],**row))
    return rows


def job(args):
    src,pace,frozen,out,n=args
    x=cached(src,n)
    ids=windows(x)
    file=pace/'实录'/(n+'.npz')
    ref=pace/'等间隔'/(n+'_100.npz')
    with np.load(file) as z:obs={k:z[k] for k in ['t','zero','z','leak']}
    matched(x['t'],obs['t'])
    with np.load(ref) as z:old=dict(z)
    matched(ids,old['indices'])
    p=json.loads(frozen.read_text())['top']
    bot,par=plant(W,p)
    rows=[]
    for mode in ['zero','z','leak']:
        def part(i):
            with patch.object(body,'estimate',lambda m,d:obs[mode][i]):
                return body.segment(bot,par,x,i,100,mode!='zero',False)
        v=body.join([part(i) for i in ids])
        for k in ['ns','imu_ns']:matched(v[k],old[k])
        np.testing.assert_array_equal(v['initial_xyz_rate'],old[mode+'_initial_xyz_rate'])
        for tag in ['wheel','contact']:
            if tag=='wheel':
                r={k:old[mode+'_'+k] for k in ('q_or_v_error','gyro_error','tilt','yaw_error')}
            else:
                r=v
                if mode=='zero':
                    with np.load(frozen.parent/(n+'_contact.npz')) as z:
                        for k in v:np.testing.assert_array_equal(v[k],z[k])
                with (out/(n+'_'+mode+'.npz')).open('xb') as f:np.savez_compressed(f,**v)
            gyro=float((r['gyro_error']**2).mean()**.5)
            rows.append(dict(source=n,model=tag,speed_init=mode,windows=len(ids),gyro_all=gyro,**body.summary(r)))
    return rows,dict(source=n,input=sha(file),prior=sha(ref))


def run(src,pace,frozen,rooms,out):
    rows=audit(rooms)
    print('receipts',sum(r['pass_window'] for r in rows),len(rows))
    out.mkdir()
    csv_out(out/'停稳窗口.csv',rows)
    with ProcessPoolExecutor(max_workers=8) as pool:
        values=list(pool.map(job,[(src,pace,frozen,out,n) for n in TRAIN+CHECK]))
    write(out/'sources.json',dict(frozen=sha(frozen),code=sha(Path(__file__)),sources=[r for a,r in values]))
    csv_out(out/'起点对照.csv',sum((r for r,_ in values),[]))
    for a,_ in values:
        for r in a:print(r['source'],r['model'],r['speed_init'],*(round(r[k],5) for k in ('speed','position','gyro_all','tilt','passed')))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))

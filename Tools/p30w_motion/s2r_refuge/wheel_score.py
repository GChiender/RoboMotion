"""Independent board-domain scoring and contrast geometry; no selection on review."""
from pathlib import Path
import sys
import numpy as np
from .wheel_math import bands,position,GRID,BANDS,cosine,require
from .wheel_roll import files,verify,GROUP,table,text,UP,old,e,q
from s2r_vantage.contact_grid import settings

WHEELS=('FL','FR','RL','RR')
COLUMNS=('time','impedance','cap','mu')


def channels(k,side,rec):
    rows=[];stamps=rec['t'];raw=rec['raw']
    require(raw.shape==(100,4,3) and 0<stamps[0] and stamps[-1]<=200_000_000,'sample size')
    steps=(stamps-1)//500_000
    for j,w in enumerate(WHEELS):
        qpos,velocity,report=raw[:,j].T
        low=abs(velocity)<=.15
        angle=position(stamps,qpos,velocity)
        for given in (0,1):
            for i,(t,d) in enumerate(GRID):
                tag=f'x{given}_{i}'
                v=rec[tag+'_vel'][:,j]
                sim_q=np.diff(rec[tag+'_q'][:,j])[0]
                _,drive,contact,loss,before,after=rec[tag+'_balance'][:,:,j].T
                mid=.5*(before+after)
                err=v-velocity
                row=dict(group=side,case=k,wheel=w,given=given,slot=i,time_ms=t,impedance=d,
                    max_period_error_ms=max(abs(np.diff(stamps)/1e6-2)),
                    n_low=low.sum(),sse_low=err[low]@err[low],sse_other=err[~low]@err[~low],
                    rmse=np.mean(err**2)**.5,valid_angle=int(angle is not None),
                    measured_rad=None if angle is None else angle[0],
                    integrated_rad=None if angle is None else angle[1],sim_rad=sim_q,
                    drive_J=(drive@mid)*.0005,contact_J=(contact@mid)*.0005,dry_J=(loss@mid)*.0005,
                    damping_J=-(after@mid)*.0005,at_cap=np.mean(abs(loss)>=1.5-1.e-5))
                for name,a,b in [('mse',err,err),('report_W',2*report,velocity),
                                ('drive_W',drive[steps],v),('real_v2',velocity,velocity),('sim_v2',v,v)]:
                    row.update({name+'_'+label:z for label,z in zip(BANDS,bands(a,b))})
                rows.append(row)
    return rows


def contrasts(k,data,given):
    with np.load(UP/(k+'.npz'))as z:
        np.testing.assert_array_equal(z['state_ns'],data['t'])
        np.testing.assert_array_equal(z['measured'],data['raw'][:,:,1])
        def velocity(a,b):
            return data[f'x{given}_{GRID.index((a,b))}_vel']
        def prev(mu,f):
            return z[f'v{given}_{settings().index((mu,f,3.))}']
        np.testing.assert_array_equal(velocity(20,.9),prev(.7,1.5))
        return np.stack([velocity(80,.9)-velocity(5,.9),velocity(20,.99)-velocity(20,.5),
                         prev(.7,1.5)-prev(.7,1.25),prev(.8,1.5)-prev(.6,1.5)],axis=-1)


def profile(side,given,entries):
    rows=[]
    grouped={**entries,'all':np.concatenate(list(entries.values()))}
    for case,array in grouped.items():
        for i,w in enumerate([*WHEELS,'all']):
            block=array[:,i] if i<4 else array.reshape(-1,4)
            norm=np.linalg.norm(block,axis=0)
            require((norm>0).all(),'zero contrast')
            unit=block/norm
            singular=np.linalg.svd(unit,compute_uv=False)
            row=dict(group=side,given=given,case=case,wheel=w,rank=np.linalg.matrix_rank(unit),
                     condition=singular[0]/singular[-1])
            for j,name in enumerate(COLUMNS):
                row['rms_'+name]=norm[j]/len(block)**.5
                for h in range(j):
                    row['cos_'+COLUMNS[h]+'_'+name]=cosine(block[:,h],block[:,j])
            rows.append(row)
    return rows


def totals(side,given,slot,cases,scores,axes,work):
    def take(rows):return [r for r in rows if int(r['given'])==given and int(r['slot'])==slot]
    metrics=take(scores);points=take(axes);rows=take(work)
    require(tuple(r['case'] for r in metrics)==cases and len(points)==76 and len(rows)==16,'cases')
    n=sum(r['n_low'] for r in rows)
    before=take(scores) if not slot else [r for r in scores if int(r['given'])==given and int(r['slot'])==0]
    row=dict(group=side,given=given,slot=slot,time_ms=GRID[slot][0],impedance=GRID[slot][1],
        improved=sum(float(r['wheel'])<float(ref['wheel']) for r,ref in zip(metrics,before)),n_low=n,
        low_rmse=(sum(r['sse_low'] for r in rows)/n)**.5,
        other_rmse=(sum(r['sse_other'] for r in rows)/(1600-n))**.5)
    for name in ('wheel','gyro','leg','mit','RL50','RR20',*WHEELS,'wx','wy','wz'):
        row[name]=np.mean([float(r[name]) for r in metrics])
    for name in ('drive_J','dry_J','contact_J','damping_J','at_cap',*(x+'_'+b for x in
                  ('mse','drive_W','report_W','real_v2','sim_v2') for b in BANDS)):
        row[name]=np.mean([r[name] for r in rows])
    for block,a,b in (('leg',0,12),('wheel',12,16),('gyro',16,19)):
        row['pass_'+block]=sum(int(r['screen']) for i,r in enumerate(points) if a<=i%19<b)
    np.testing.assert_allclose(sum(row['mse_'+b] for b in BANDS),
                               np.mean([float(r['wheel'])**2 for r in metrics]),atol=1e-12)
    return row


def report(out):
    screen=[];work=[];profiles=[];peak=[]
    for side,cases in [('dev',q.TRAIN),('review',q.REVIEW)]:
        tag=GROUP[side]
        lock=text(out/(tag+'冻结.json'))
        verify(lock,out)
        if side=='dev':chosen=lock['chosen']
        scores=table(out/(tag+'指标.csv'))
        axes=table(out/(tag+'逐轴.csv'))
        torque=table(out/(tag+'力矩.csv'))
        peak.extend(abs(float(r['sim_closure_peak'])) for r in torque)
        blocks=[{},{}];terms=[]
        for case in cases:
            with np.load(out/(case+'.npz'))as z:record=dict(z)
            terms.extend(channels(case,side,record))
            for b in range(2):
                blocks[b][case]=contrasts(case,record,b)
        for b in range(2):
            profiles.extend(profile(side,b,blocks[b]))
            for slot in range(len(GRID)):
                row=totals(side,b,slot,cases,scores,axes,terms)
                row.update(selected=int(slot==chosen))
                screen.append(row)
        work.extend(terms)
    require(len(screen)==44 and len(work)==704 and len(profiles)==100,'count')
    e.table(out/'频带与轮功.csv',work)
    e.table(out/'约束灵敏度.csv',profiles)
    e.table(out/'组间.csv',screen)
    e.write(out/'回执.json',dict(chosen=chosen,settings=GRID[chosen],applied=False,rollouts=176,
         exact=16,closure_peak=max(peak),source=e.sha(Path(__file__)),files=files(out)))
    print('selected',GRID[chosen],'closure_peak',max(peak))


if __name__=='__main__':report(Path(sys.argv[1]))

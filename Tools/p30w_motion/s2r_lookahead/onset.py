"""Read-only D opening diagnostics, preserving the original archive's board clock."""
from pathlib import Path
import sys,json
import numpy as np
from s2r_passage.ground_raw import source,MS,require,sha,D,PINS
from s2r_sweep.seeded import inclination
from s2r_sweep.clock_review import table
from .last_roll import OLD,PIN


def compare(grid,ref,real,model,names,name,unit,threshold,meta):
    require(real.shape==model.shape==(len(grid),len(names)) and
            np.isfinite(real).all() and np.isfinite(model).all(),'shape')
    delta=abs(real-model)
    axis=delta.argmax(1)
    peak=delta.max(1)
    bad=peak>threshold
    hits=np.flatnonzero(bad)
    runs=np.flatnonzero(bad[:-2]&bad[1:-1]&bad[2:])
    a=meta['start_ns']
    warm=(grid>=a)&(grid<a+200*MS)
    require(sum(warm)==10 and np.all(np.diff(grid[warm])==20*MS),'warm clock')
    j=axis[0]
    r=dict(**meta,signal=name,unit=unit,threshold=threshold,first_sample_ns=grid[0],
           raw_sample_ns=ref[0],sample_offset_ms=(grid[0]-a)/MS,axis=names[j],
           real=real[0,j],sim=model[0,j],initial_abs=peak[0],
           initial_breach=int(bad[0]),rmse_200ms=np.sqrt(np.mean(delta[warm]**2)),
           worst_axis_rmse_200ms=np.sqrt(np.mean(delta[warm]**2,axis=0)).max())
    for label,ix in [('first',hits),('run3',runs)]:
        if not len(ix):continue
        k=ix[0]
        r.update({label+'_'+field:v for field,v in dict(ns=grid[k],ms=(grid[k]-a)/MS,
                  real_ns=ref[k],axis=names[axis[k]],abs=peak[k]).items()})
    return r


def series(key,raw):
    p=OLD/(key+'_history.npz')
    require(sha(p)==json.loads((OLD/'回执.json').read_text())['sha'][p.name],'history digest')
    with np.load(p) as f:z=dict(f)
    end=z['switch'][0]
    keep=z['t']<end
    t=z['t'][keep]
    x=z['x'][keep]
    a=t[0]
    axes=list(z['axes'])
    order=[list(raw['joint_names']).index(n) for n in axes]
    jt,it,mt=raw['send_ns'],raw['raw_imu_send_ns'],raw['raw_target_send_ns']
    j=jt.searchsorted(t,'right')-1
    i=it.searchsorted(t,'right')-1
    require(min(j[0],i[0])>=0 and max(t-jt[j])<=4*MS and max(t-it[i])<=10*MS,'feedback age')
    pos=raw['q'][j][:,order]
    vel=raw['dq'][j][:,order]
    imu=raw['raw_imu'][i]
    tilt=inclination(imu[:,6:10],x[:,[4,5,6,3]])
    idx=z['index'][z['tick'][z['index']]<end]
    tick=z['tick'][idx]
    # Scoring only. Pair an issued MIT packet to the closest board packet, not to the previous 2 ms value.
    h=mt.searchsorted(tick)
    require(h.min()>0 and h.max()<len(mt),'MIT support')
    h=np.where(mt[h]-tick<tick-mt[h-1],h,h-1)
    require(max(abs(tick-mt[h]))<MS,'MIT offset')
    u=raw['raw_target']
    real=u[h][:,order,:6]
    sim=z['mit'][idx]
    require(np.array_equal(real[:,12:,4],sim[:,12:,4]),'walk phase mismatch')
    switched=np.flatnonzero(np.all(real[:,12:,4]==3,1))[0]
    prior=np.flatnonzero((mt[1:]<a)&np.all(u[:-1,order[12:],4]==3,1)&np.all(u[1:,order[12:],4]==5,1))[-1]+1
    ct,cmd=raw['cmd_t'],raw['cmd']
    active=np.any(cmd!=0,axis=1)
    on=np.flatnonzero((ct>=a)&active)[0]
    off=np.flatnonzero((ct<a)&active)[-1]+1
    require(ct[off]<a and abs(ct[on]-a-200*MS)<MS,'opening SE2')
    v=raw['dq'][(jt>=a-1000*MS)&(jt<a)][:,order]
    meta=dict(series=key,start_ns=a,first_yaw_ns=ct[on],first_yaw_ms=(ct[on]-a)/MS,
         previous_zero_ms=(ct[off]-a)/MS,previous_stand_ms=(mt[prior]-a)/MS,
         real_walk_ms=(mt[h[switched]]-a)/MS,sim_walk_ms=(tick[switched]-a)/MS,
         tilt_deg=tilt[0],previous_1s_leg_speed_peak=max(abs(v[:,:12]).ravel()),
         previous_1s_wheel_speed_peak=max(abs(v[:,12:]).ravel()),
         max_mit_skew_ms=max(abs(tick-mt[h]))/MS,raw_sha=PINS[D/'备份/全场母源.npz'],sim_sha=sha(p))
    return [
        compare(t,jt[j],pos[:,:12],x[:,10:22],axes[:12],'leg','rad',.02,meta),
        compare(t,jt[j],vel[:,12:],x[:,38:42],axes[12:],'wheel','rad/s',.15,meta),
        compare(t,it[i],imu[:,3:6],x[:,7:10],['gx','gy','gz'],'gyro','rad/s',.05,meta),
        compare(tick,mt[h],real[:,:12,0],sim[:,:12,0],axes[:12],'mit_leg','rad',.02,meta),
        compare(tick,mt[h],real[:,12:,1],sim[:,12:,1],axes[12:],'mit_wheel','rad/s',.15,meta)]


def main(out):
    require(sha(OLD/'回执.json')==PIN,'history receipt')
    raw=source('D')
    rows=series('D1',raw)+series('D2',raw)
    require(len(rows)==10,'signals')
    out.mkdir(parents=True,exist_ok=True)
    table(out,'起始',rows)
    lines=['# D 场在转向前已出现腿位偏差','',
        '首个可比帧已经超过腿位筛查值。两组都在转向 SE2 前约 200 ms 出现偏差，无法从这两段确定更早的首次分离时间。','',
        '|组|距前次站立 ms|初始最差腿轴与差 rad|前 200 ms 腿位 RMSE rad|初始最大轮速差 rad/s|初始倾角差 °|首拍 MIT 最大腿目标差 rad|',
        '|---|---:|---|---:|---:|---:|---|']
    for b in (0,5):
        a,w,_,u,_=rows[b:b+5]
        lines.append(f"|{a['series']}|{-a['previous_stand_ms']:.3f}|{a['axis']} {a['initial_abs']:.6f}|"
                     f"{a['rmse_200ms']:.5f}|{w['initial_abs']:.6f}|{a['tilt_deg']:.3f}|{u['axis']} {u['initial_abs']:.6f}|")
    lines.extend(['','D1 刚结束前一动作，D2 开场前一秒四轮速度绝对值均低于 0.008 rad/s，仍保留腿姿差异。两次仿真使用相同的预热姿态。初态和控制历史都应继续核对，不能单凭这两段归因于电机、轮滑或时延。','',
        '[起始记录](起始.csv)只看开场到首次左转结束前。起点为各自 history 轨迹首个 t。按轴名匹配，反馈用板时不晚于比较点的最新包，仿真 x 的列区间 [10,22)、[38,42)、[7,10) 对应腿位置、轮速、陀螺。目标按 tick[index] 与最近一包实际 MIT 配对，仅用于事后评分，两组首个策略拍都在 +1.5 ms。','',
        '腿位和腿目标阈值 0.02 rad，轮速与轮目标 0.15 rad/s，陀螺 0.05 rad/s。这里只借用筛查数值做逐帧诊断。first 为任一轴首次超出，run3 为连续三次组内最大误差超出的首拍，轴可变化。前 200 ms 的 RMSE 合并十帧与该组全部轴。D1、D2 来自同一场历史记录。'])
    with (out/'初态.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print('10 rows',out)


if __name__=='__main__':main(Path(sys.argv[1]))

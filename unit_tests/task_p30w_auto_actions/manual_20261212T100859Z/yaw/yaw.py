"""Read sealed P30W files and identify signed hand-controlled yaw intervals offline."""
from pathlib import Path
import json, gzip, sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]/"Tools/p30w_motion"))
from auto_action_data import _motion_codec
from auto_turn_tail import SE2, _shard_rows
from auto_action_sdk import IMU, decode_imu_heading
from measure_yaw_trial import CROSS_CHECK_DEG, STILL_RATE, SPAN_DEG, WINDOW, NS, CODEC
MS=1_000_000

def runs(t,z):
    out=[]
    for i in np.flatnonzero(z):
        i=int(i)
        if out and 0<t[i]-t[out[-1][1]]<=WINDOW and z[i]*z[out[-1][1]]>0:
            out[-1]=(out[-1][0],i)
        else:
            out.append((i,i))
    return out

def gaps(t,h,bt,ht):
    dt,dh=np.diff(t)/MS,np.diff(h)/MS
    return [dict(host_ns=int(h[i+1]),board_ns=int(t[i+1]),board_ms=float(dt[i]),host_ms=float(dh[i]))
            for i in np.flatnonzero((dt>bt)|(dh>ht)|(dt<=0)|(dh<0))]

def analyse(start,h,t,yaw,g,ah,a,x,y,z):
    if len(h)<2 or len(a)<2 or np.any(np.diff(t)<=0) or np.any(np.diff(a)<=0) or not np.all(np.isfinite([x,y,z])):
        raise ValueError("missing, reset or invalid stream")
    spans=runs(a,z)
    report=dict(start_mono_ns=start,imu=len(t),se2=len(a),imu_gaps=gaps(t,h,10,20),se2_gaps=gaps(a,ah,100,100),
                x_nonzero=int(np.count_nonzero(x)),y_nonzero=int(np.count_nonzero(y)),
                yaw_nonzero=int(np.count_nonzero(z)),turns=[],in_place_verified=False)
    for k,(i,j) in enumerate(spans):
        sign=int(np.sign(z[i]))
        end=min(j+1,len(a)-1)
        zero=bool(j+1<len(a) and z[end]==0)
        pre=max(a[i]-WINDOW,a[spans[k-1][1]+1] if k else a[0])
        stop=min(a[end]+2*NS,a[spans[k+1][0]] if k+1<len(spans) else a[-1],t[-1])
        lo=max(0,np.searchsorted(t,pre,side="right")-1)
        hi=np.searchsorted(t,stop,side='right')
        s=slice(lo,hi)
        c=slice(i,j+1)
        b=t[s]
        r=dict(sequence=k+1,direction="CW" if sign<0 else "CCW",command_host_ns=[int(ah[i]),int(ah[end])],
               offset_s=[float((ah[q]-start)/NS) for q in [i,end]],command_board_ns=[int(a[i]),int(a[end])],
               release_zero=zero,command_samples=int(np.count_nonzero(z[c])),pause_samples=int(np.sum(z[c]==0)),
               x_nonzero=int(np.count_nonzero(x[c])),y_nonzero=int(np.count_nonzero(y[c])),
               peak_abs_xy=[float(np.max(np.abs(d[c]))) for d in [x,y]],yaw_range=[float(min(z[c])),float(max(z[c]))],
               issues=[],measured_deg=None,signed_turns=None)
        report['turns'].append(r)
        issues=r['issues']
        if not zero: issues.append("no_zero_release")
        if len(b)<2 or b[0]>a[i] or b[-1]<a[j]:
            issues.append("imu_coverage")
            continue
        r['window_host_ns']=[int(h[lo]),int(h[hi-1])+1]
        imu_gaps=gaps(b,h[s],10,20)
        r['imu_gaps']=imu_gaps
        if imu_gaps: issues.append('imu_gap')
        if gaps(a[max(0,i-1):end+1],ah[max(0,i-1):end+1],100,100): issues.append('se2_gap')
        dt=np.diff(b)/NS
        angles=np.degrees(np.unwrap(yaw[s]))
        gg=g[s]
        diff=np.diff(angles)
        if np.any(np.abs(np.radians(diff))>np.minimum(np.pi/2,np.maximum(1,np.maximum(abs(gg[:-1]),abs(gg[1:])))*dt+.02)):
            issues.append("imu_jump")
        if max(dt)>.1 or 'imu_jump' in issues:
            continue
        first=np.searchsorted(b,a[i])
        last=max(0,np.searchsorted(b,b[-1]-WINDOW,side='right')-1)
        if not first or last<first or len(b)-last<2:
            issues.append('short_window')
            continue
        bias=float(np.median(gg[:first]))
        if abs(bias)>STILL_RATE:
            issues.append("initial_bias")
        if a[i]-b[0]<WINDOW or b[last]<a[end] or b[-1]-b[last]<WINDOW:
            issues.append("short_quiet")
        for name,w in [('pre',slice(None,first)),('post',slice(last,None))]:
            span=float(np.ptp(angles[w]))
            peak=float(np.max(abs(gg[w]-bias)))
            r[name]=dict(board_ns=[int(b[w][0]),int(b[w][-1])],span_deg=span,peak_abs_gyro_rad_s=peak,
                         duration_s=float((b[w][-1]-b[w][0])/NS))
            if span>SPAN_DEG or peak>STILL_RATE:
                issues.append(name+'_not_still')
        angles-=np.median(angles[:first])
        integrated=np.r_[0,np.cumsum(np.degrees((.5*(gg[1:]+gg[:-1])-bias)*dt))]
        gyro_deg=float(np.median(integrated[last:])-np.median(integrated[:first]))
        observed=float(np.median(angles[last:]))
        r.update(diagnostic_unwrapped_deg=observed,peak_directed_deg=float(sign*np.max(sign*angles)),
                 gyro_deg=gyro_deg,gyro_bias_rad_s=bias,gyro_minus_heading_deg=gyro_deg-observed,
                 peak_rate_rad_s=float(np.max(abs(gg-bias))),crossings=[])
        if abs(gyro_deg-observed)>CROSS_CHECK_DEG: issues.append("gyro_check")
        if sign*observed<=SPAN_DEG: issues.append("wrong_direction_or_small")
        if not issues:
            r.update(measured_deg=observed,signed_turns=observed/360)
        for degree in (360,720,1080,1440,1800,2160):
            through=np.flatnonzero(sign*angles>=degree-1e-9)
            if len(through) and through[0]>0:
                p=through[0]
                r['crossings'].append(dict(deg=degree*sign,host_ns=int(h[lo+p]),board_ns=int(b[p]),
                        elapsed_s=float((b[p]-a[i])/NS),bracket_ms=float((b[p]-b[p-1])/MS),strict=not issues))
        settled=(np.abs(gg-bias)<=STILL_RATE)&(np.abs(angles-observed)<=SPAN_DEG)
        bad=np.flatnonzero(~settled)
        stable_start=max(int(np.searchsorted(b,a[end])),int(bad[-1]+1) if len(bad) else 0)
        r['end_quiet_span_s']=float((b[-1]-b[stable_start])/NS) if stable_start<len(b) else 0.
    return report

def collect(source,imu_source,lo,hi):
    sys.path.insert(0,str(CODEC))
    codec=_motion_codec()
    se2=[]
    for h,w in _shard_rows(source,SE2,lo,hi-1,[]):
        m=codec.decode(w)
        if len(w)!=49 or m.schema_version!=codec.SCHEMA_VERSION or m.send_time_ns<=0: raise ValueError('bad_se2')
        se2.append((h,m.send_time_ns,m.x,m.y,m.yaw))
    imu=[(h,*decode_imu_heading(w)) for h,w in _shard_rows(imu_source,IMU,lo,hi-1,[])]
    return analyse(lo,*map(np.array,zip(*imu)),*map(np.array,zip(*se2)))

def read(p):
    return json.loads(p.read_bytes())

def review(base):
    c=read(base/'capture.json')
    meta=read(base/'session.json')
    if c['state'] not in ('completed','incomplete') or meta['source_kind']!='real' or meta['device']!='P30W-C0-HW0D3':
        raise ValueError("closed P30W capture required")
    if len(list((base/"raw").glob('*.jsonl.gz')))!=c['closed_segments']: raise ValueError('shard count')
    report=collect(base,base,c['start_mono_ns'],c['stop_mono_ns']+1)
    if report['imu']!=c['frames'][IMU] or report['se2']!=c['frames'][SE2]: raise ValueError('packet mismatch')
    report.update(source=str(base),capture_id=meta['capture_id'],state=c['state'],queue_loss=c['queue_loss_by_topic'])
    return report

if __name__=='__main__':
    print(json.dumps(review(Path(sys.argv[1])),indent=2,ensure_ascii=False,allow_nan=False))

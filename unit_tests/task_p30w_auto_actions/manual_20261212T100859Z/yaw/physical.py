"""Additional diagnostic. Do not replace original releases with presumed stop events."""
import math
from inspect_angle import (r, p, start, cmd, np, NS, MS, tm, h, t, raw, angles, gg, ah, a, x, y, z, dual, json, window)
from latentos.codec import ImuData
from yaw import IMU
all_imu,all_raw,_=dual.load(p,window)
ph,pt,*_=all_imu
edges=np.memmap(p/'定向遥测实录/接收边沿.bin',mode='r',dtype=dual.DTYPE)
def data(wire):
    m=ImuData.decode(wire.tobytes());q=m.quaternion
    roll=math.atan2(2*(q.w*q.x+q.y*q.z),1-2*(q.x*q.x+q.y*q.y))
    pitch=math.asin(max(-1,min(1,2*(q.w*q.y-q.z*q.x))))
    return ((math.sin(roll)*m.angular_velocity.y+math.cos(roll)*m.angular_velocity.z)/math.cos(pitch),roll,pitch)
rate,roll,pitch=np.array(list(map(data,raw))).T
def epoch(b):
    return float((h[np.searchsorted(t,b)]-start)/NS)
def selection(s,e):
    return (t>=s)&(t<=e)
def snapshot(mask,label):
    ids=np.flatnonzero(mask)
    assert ids.size>=1
    return dict(name=label,board_ns=[int(t[ids[0]]),int(t[ids[-1]])],
                h_range_s=[float((h[ids[0]]-start)/NS),float((h[ids[-1]]-start)/NS)],
                count=len(ids),angle_deg=float(np.median(angles[mask])),
                span_deg=float(np.ptp(angles[mask])),peak_rad_s=float(np.max(abs(rate[mask]))),
                gyro_mean=float(np.mean(rate[mask])),quiet=bool(len(ids)>=99 and np.ptp(angles[mask])<=.5 and np.max(abs(rate[mask]))<=.045))
def at(b): return np.arange(len(t))==np.searchsorted(t,b)
def before(b): return (t>=b-500*MS)&(t<b)
q1=(x!=0)|(y!=0)
assert q1.sum()==r['parent']['x_nonzero']
assert np.all(z[q1]==0)
assert len(cmd)==6
c=[v['command_board_ns'] for v in cmd]
qbase=before(a[np.flatnonzero(q1 & (a>c[1][1]+4*NS))[0]])
q3=before(c[4][0])
q4=before(c[5][0])
qtail=selection(c[5][1]+2*NS,c[5][1]+2500*MS)
qstart=before(c[1][0])
quiet=[qstart,qbase,q3,q4,qtail]
for q in quiet: assert snapshot(q,'')['quiet']
bias=np.mean(rate[np.logical_or.reduce(quiet)])
def integrate(v):
    return np.r_[0,np.cumsum(np.degrees(.5*(v[:-1]+v[1:])*np.diff(t)/NS))]
integral=integrate(rate-bias)
raw_int=integrate(rate)
def diff(v,q,z): return float(np.median(v[z])-np.median(v[q]))
def stats(q,z):
    lo,hi=t[q][0],t[z][-1]
    ng=selection(lo,hi); n2=(pt>=lo)&(pt<=hi)
    key=dual.pair(pt[n2],ph[n2],all_raw[n2],t[ng],h[ng],raw[ng])
    dtheta=diff(angles,q,z)
    dgyro=diff(integral,q,z)
    return dict(unwrapped_deg=dtheta,signed_turns=dtheta/360,completed_whole_turns=int(abs(dtheta)//360),
                corrected_integral_deg=dgyro,gyro_minus_yaw_deg=dgyro-dtheta,unbiased_not_applied_deg=diff(raw_int,q,z),
                paired=key,board_interval_ns=[int(lo),int(hi)],host_interval_ns=[int(h[q][0]),int(h[z][-1])+1],
                max_roll_pitch_deg=[float(np.max(abs(np.degrees(v[ng])))) for v in (roll,pitch)])
find=selection(c[2][1],c[3][0]+NS)
peak=np.flatnonzero(find)[np.argmax(angles[find])]
qp=at(t[peak])
q2=at(c[2][0])
qs=[q2,qp,q3,q4,qtail]
res=dict(source=str(p),note='Additional board-time diagnostic only. First segment begins during residual translation. First reversal is a peak, not a stationary endpoint. Separate host-time quality checks apply.',
    bias_rad_s=float(bias),quiet_bias_windows=[snapshot(q,k) for q,k in zip(quiet,['before_short_turn','before_translation','before_long_left_2','before_long_right_2','end'])],
    first_unsettled_start=snapshot(q2,'first_nonzero_long_yaw'),first_reversal=snapshot(qp,'peak_between_first_two_long_segments'),
    first_reversal_after_release_s=float((t[peak]-c[2][1])/NS),first_reversal_after_second_command_s=float((t[peak]-c[3][0])/NS),
    before_translation_to_first_yaw=stats(qbase,q2),before_translation_to_first_peak=stats(qbase,qp),
    first_probe=r['parent']['turns'][0],short_probe=cmd[1],mixed=[],long=[],edge_summary={})
idx=np.flatnonzero(q1)
for ids in np.split(idx,np.flatnonzero(np.diff(idx)>1)+1):
    i,j=ids[0],ids[-1]
    res['mixed'].append(dict(count=len(ids),host_s=[float((ah[i]-start)/NS),float((ah[j]-start)/NS)],
        board_ns=[int(a[i]),int(a[j])],x_range=[float(np.min(x[ids])),float(np.max(x[ids]))],
        y_range=[float(np.min(y[ids])),float(np.max(y[ids]))],y_nonzero=int(np.sum(y[ids]!=0))))
res['last_xy_before_long_yaw_s']=float((c[2][0]-a[idx[-1]])/NS)
res['first_zero_xy_before_long_yaw_s']=float((c[2][0]-a[idx[-1]+1])/NS)
for k,(l,u) in enumerate(zip(qs[:-1],qs[1:]),start=2):
    m=stats(l,u)
    m['command_sequence']=k+1
    m['direction']=cmd[k]['direction']
    m['signed_deg_to_release_from_reference']=diff(angles,l,at(c[k][1]))
    m['motion_after_release_to_endpoint_deg']=diff(angles,at(c[k][1]),u)
    m['axis_mixed_when_yaw_nonzero']=bool(np.any(q1&(a>=c[k][0])&(a<c[k][1])))
    m['strict_valid']=False
    res['long'].append(m)
res['first_command_to_final']=stats(q2,qtail)
res['before_translation_to_final']=stats(qbase,qtail)
for k,name in enumerate(dual.TOPICS):
    b=edges[(edges['topic_index']==k)&(edges['board_send_realtime_ns']>=t[q2][0])&
            (edges['board_send_realtime_ns']<=t[qtail][-1])]
    gaps=dual.edge_issues(b,k)
    res['edge_summary'][name]=dict(n=len(b),seq=[int(b['sequence'][0]),int(b['sequence'][-1])],
        max_board_ms=float(np.max(np.diff(b['board_send_realtime_ns']))/MS),max_host_ms=float(np.max(np.diff(b['host_receive_monotonic_ns']))/MS),
        seq_breaks=int(np.count_nonzero(np.diff(b['sequence'])!=1)),issues=gaps)
print(json.dumps(res,indent=2,ensure_ascii=False))

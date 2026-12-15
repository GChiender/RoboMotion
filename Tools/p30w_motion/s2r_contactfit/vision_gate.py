"""Post hoc advisory angular-rate check. No output grants permission to move."""
import numpy as np
from .vision_run import Path,read,table,MS,f,offline,sys,verify,require


def evidence(stamps,arrivals,rates,decision):
    n=arrivals.searchsorted(decision,side='right')
    if not n:return 'short'
    if decision-arrivals[n-1]>20*MS:return 'stale'
    s=stamps[:n]
    i=s.searchsorted(s[-1]-500*MS,'right')-1
    if i<0:return 'short'
    gap=np.diff(s[i:])
    host=np.diff(arrivals[i:n])
    if np.any((gap<=0)|(gap>10*MS)|(host<0)|(host>20*MS)):return 'gap'
    w=rates[i:n]
    if not np.isfinite(w).all():return 'invalid'
    return 'quiet' if abs(w).max()<=.05 else 'moving'


def main(root):
    verify(root)
    out=[]
    with np.load(f.RAW/'主操作段_原频率.npz') as z:
        t=z['imu_board_ns']
        h=z['imu_host_mono_ns']
        w=z['imu'][:,5]
    require((np.diff(t)>0).all() and (np.diff(h)>0).all(),'clock order')
    for group in ('D1','D2'):
        for mode in ('','轻量'):
            folder=root/group/mode
            events=read(folder/'惯导低速.csv')
            for r,cost in zip(read(folder/'评分.csv'),read(folder/'时间.csv'),strict=True):
                rx=int(r['rx']);b=int(r['board'])
                start=h.searchsorted(rx-700*MS)
                n=h.searchsorted(rx,'right')
                result=evidence(t[start:n],h[start:n],w[start:n],rx)
                event=[s for s in events if int(s['start'])<=b]
                board_delta=None;host_delta=None
                if event and event[-1]['quiet'] and int(r['held']):
                    board_delta=(b-int(event[-1]['quiet']))/MS
                    host_delta=(rx-int(event[-1]['rx_quiet']))/MS
                require(n-1==int(r['pred']) and rx==int(cost['rx']),'causality')
                good=int(r['low']) and result=='quiet'
                out.append(dict(batch=group,method=mode or '稠密',seq=r['seq'],board=b,host=rx,
                  last_imu=n-1,rate_condition=result,image_low=r['low'],image_event=r['held'],
                  double_low=int(good),both_event=int(bool(good and int(r['held']))),
                  delta_board_ms=board_delta,delta_host_ms=host_delta))
    table(root/'交叉检查.csv',out)
    for q in out:
        if q['image_event']=='1':print(q)


if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]))

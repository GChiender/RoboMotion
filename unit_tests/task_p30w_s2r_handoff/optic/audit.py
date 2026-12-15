"""Check historical gyro delivery with an independent quadrature and interpolation."""
import numpy as np
import sys,json,csv,sqlite3
from pathlib import Path
from collections import Counter

s,out=map(Path,sys.argv[1:])
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
db=sqlite3.connect((s/'时间对齐/逐帧IMU.sqlite3').as_uri()+'?mode=ro&immutable=1',uri=True)
ids,t,at,rate=map(np.array,zip(*db.execute('select id,send_ns,host_rx_mono_ns,wz from imu order by id')))
def yaw(a,b):
    l,r=np.searchsorted(t,[a,b])
    # Truncate the first and last trapezoids exactly at the target times.
    tm=np.r_[a,t[l:r],b]-a
    w=np.interp(tm,t[l-1:r+1]-a,rate[l-1:r+1])
    return np.degrees(np.trapz(w,tm*1e-9))
st=set(a['sha256']for a in read(out/'首圈模板.csv'))
for group in ('D1','D2'):
    print(group)
    x=read(out/(group+'视觉.csv'))
    tm={};phase={}
    for c in ('video0','video2'):
        xx=[r for r in x if r['camera']==c]
        assert all(r['sha256'] not in st for r in xx)
        st.update(r['sha256'] for r in xx)
        tm[c]=np.array([int(r['board_ns']) for r in xx])
        phase[c]=np.degrees(np.unwrap(np.radians([float(r['phase']) for r in xx])))
    stamps={(r['camera'],r['seq']):int(r['board_ns']) for r in x}
    def delta(c,a,b):
        m=tm[c]
        return float(np.diff(np.interp([0,b-a],m-a,phase[c]))[0])
    instant=read(out/(group+'补偿.csv'))
    print('fixed by side',Counter((x['cam'],x['available']) for x in instant))
    for r in instant:
        a,b,h=map(int,[r['t_ns'],r['target_ns'],r['rx_ns']])
        k=np.searchsorted(t,b)
        assert int(r['available'])==int(at[k]<=h)
        if r['available']=='1':
            assert abs(yaw(a,b)-float(r['gyro_delta']))<1e-9
            assert abs(yaw(a,b)-delta(r['cam'],a,b)-float(r['compensated']))<1e-8
    release=read(out/(group+'交付复验.csv'))
    errors={};future=[]
    for r in release:
        c=r['camera']
        if c=='mean':continue
        a,b,h=stamps[c,r['seq']],int(r['gyro_stamp']),int(r['clock'])
        j=np.searchsorted(at,h,side='right')-1
        assert ids[j]==int(r['gyro_last']) and b==t[j] and abs(yaw(a,b)-float(r['gyro_increment']))<1e-9
        if r['supported']=='1':
            err=yaw(a,b)-delta(c,a,b);errors[c,r['seq']]=err
            assert abs(err-float(r['transport']))<1e-8
            future.append(int(r['score_rx'])-h)
    fused=[r for r in release if r['camera']=='mean']
    for r in fused:assert abs(float(r['transport'])-sum(errors[c,r['seq']]for c in tm)/2)<1e-8
    print('paired',len(fused),'late scoring image',sum(u>0 for u in future),len(future),'frames min lead',min(future))
    for tag in ['all','current','supported']:
        use=[r for r in fused if tag=='all' or (int(r['current']) and not int(r['fault']) and (tag=='current' or int(r['ref_ok'])))]
        e=np.array([abs(float(r['transport'])) for r in use])
        u=np.array([abs(float(r['constant'])) for r in use])
        print(tag,len(e),'rmse',np.sqrt(np.mean(e*e)),'above 1',sum(e>1),'peak',max(e),use[e.argmax()]['seq'],
          'worse than constant',sum(e>u),'worse than hold',sum(e[i]>abs(float(r['hold']))for i,r in enumerate(use)))
    print('input only',Counter((r['current'],r['fault'])for r in release if r['camera']=='video0'))
print('distinct',len(st))

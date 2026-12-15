"""Separate receipt time, zero command, peak displacement and physical settling."""
from pathlib import Path
import numpy as np
from s2r_mission.branch import m,read,require,csv_out

def settled(peak,spin,minimum):
    require(peak.shape==spin.shape and peak.ndim==1 and np.isfinite([peak,spin]).all() and
            min(np.min(peak),np.min(spin))>=0,'bad physical trace')
    valid=(peak<=.01)&(spin<=.05)
    # End of first complete 500 ms window at or after the last non-quiet tick.
    start=max(minimum,int(np.max(np.r_[0,np.flatnonzero(~valid)+1])))
    return start+25 if start+25<=len(peak) else None


def run(root):
    out=[];curves=[]
    for batch in ['压力','按需','共模']:
        for r in read(root/(batch+'核验')/'任务.csv'):
            if r['condition']=='normal':continue
            method='common' if batch=='共模' else r['arm']
            f=root/r['path'];require(m.sha(f)==r['trace'],'trace')
            t0=int(r['onset']);j=t0//20
            dt=int(r['lag_ms']);veto=dt//20
            require(t0%20==dt%20==0 and t0+dt==int(r['review_ms']),'veto clock')
            length=int(r['material_ms'])//20
            with np.load(f) as z,np.load(f.parent.parent/'hold.npz') as h:
                xy=z['plant'][j-1:,:2]
                y=z['observations'][j:,2:4]
                speed=h['peak_xy'][160+j:];spin=h['peak_spin'][160+j:]
                require(not z['command'][j:].any() and not z['requested'][j:].any(),'already stopped')
                require(np.array_equal(y,y[:1].repeat(len(y),axis=0)),'frozen XY')
                mu=h['mu'][160+j:]
                friction=.02 if length==50 else .04
                # capture records a zero when a given wheel is not in contact at the last substep.
                contact=mu[:length]!=0
                require(len(mu)==len(speed)==len(xy)-1 and contact.any() and np.all(mu[:length][contact]==friction),'material')
            anchor=xy[veto]
            shift=1000*np.linalg.norm(xy-xy[0],axis=1)
            max_delta=1000*np.max(np.linalg.norm(xy[veto:]-anchor,axis=1))
            require(abs(float(r['peak_mm'])-shift.max())<1.e-6,'wrong peak')
            crossing=np.flatnonzero(shift>80)
            stop=settled(speed,spin,veto)
            key=dict(site=r['site'],injection=r['condition'],method=method)
            out.append(dict(**key,trace=r['trace'],onset=t0,veto=dt,mu=friction,missing_wheel_ticks=int((~contact).sum()),duration_ms=20*length,
                at_alarm_mm=shift[veto],peak_mm=shift.max(),t_peak_ms=int(shift.argmax()*20),after_alarm_mm=max_delta,
                over80_ms=int(crossing[0]*20) if len(crossing) else None,peak_speed_mm_s=speed.max()*1000,
                settle_ms=stop*20 if stop is not None else None,trace_ms=20*len(speed),last_mm=shift[-1]))
            if method=='base':
                for i,z in enumerate(shift):
                    curves.append(dict(**key,elapsed_ms=i*20,mm=z,peak_speed_mm_s=1000*speed[i-1] if i else None))
    require(len(out)==32 and len(set((q['site'],q['injection'],q['method']) for q in out))==32,'rows')
    return out,curves


if __name__=='__main__':
    import sys
    a,b=run(Path(sys.argv[1]))
    csv_out(Path(sys.argv[2]),a);csv_out(Path(sys.argv[3]),b)
    print('scenarios / hashes / settled',len(a),len(set(v['trace'] for v in a)),sum(v['settle_ms'] is not None for v in a))
    for k in ['at_alarm_mm','peak_mm','after_alarm_mm','peak_speed_mm_s','settle_ms','over80_ms']:
        x=[v[k] for v in a if v[k]!=None]
        print(k,len(x),min(x),max(x))

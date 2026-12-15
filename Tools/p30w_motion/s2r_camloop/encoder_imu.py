"""D10 diagnostic after model freeze. Equivalent intervals are not hardware timestamps."""
from pathlib import Path
import sys
import numpy as np
from .encoder_run import prior,real,rotations,output
from .encoder import angles,implied,MS

def audit(dest):
    _,r,_,parts=prior.split(None)
    rows=[]
    peak=[]
    for name,on,off in parts:
        it=r['raw_imu_send_ns']
        sel=(it>=on)&(it<off)
        t=it[sel]
        imu=r['raw_imu'][sel]
        angle=np.diff(angles(rotations(imu[:,[9,6,7,8]])),axis=0)[:,2]
        w=.5*(imu[1:,5]+imu[:-1,5])
        board_ms=np.diff(t)/MS
        eq=implied(angle,w)
        raw=angle*1e3/board_ms-w
        hit=[abs(eq-k)<.25 for k in (2.5,5.,7.5)]
        flag=hit[0]|hit[2]
        ids=np.flatnonzero(flag)
        both=flag[:-1]&flag[1:]
        coarse=angle*1e3-w*board_ms
        rows.append(dict(clip=name,n=len(w),spin=int(np.isfinite(eq).sum()),
               min_board=board_ms.min(),max_board=board_ms.max(),
               near25=int(hit[0].sum()),near50=int(hit[1].sum()),near75=int(hit[2].sum()),
               pairs=int(both.sum()),opposite=int((both&(raw[1:]*raw[:-1]<0)).sum()),
               first_ms=(t[ids[0]]-on)/MS if len(ids) else None,last_ms=(t[ids[-1]+1]-on)/MS if len(ids) else None,
               raw_rms=real.rms(raw),pair_rms=real.rms((coarse[1:]+coarse[:-1])/(board_ms[1:]+board_ms[:-1])),
               peak=max(abs(raw))))
        i=np.argmax(abs(raw))
        for j in range(max(0,i-4),min(len(w),i+5)):
            peak.append(dict(clip=name,idx=j,send_ns=t[j],board_ms=board_ms[j],step_z_rad=angle[j],
                       gyro_z=w[j],equiv_ms=eq[j] if np.isfinite(eq[j]) else None,error_rads=raw[j]))
    output(dest,'姿态节拍',rows)
    output(dest,'峰值',peak)

if __name__=='__main__':audit(Path(sys.argv[1]))

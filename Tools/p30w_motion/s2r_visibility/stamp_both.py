"""Secondary sensitivity only. Do not alter the original single-camera scoring."""
from pathlib import Path
import sys
import numpy as np
from .stamp import curve, nomination, require
from .stamp_score import records, table
from .stamp_data import V,sha

def both(ticks,a,b):
    return {i for i in a&b if i in ticks and i-1 in ticks}

def run(dest):
    pairs=records(dest,'逐对')
    gyro=records(dest,'惯导')
    images=records(dest,'原帧')
    segments=records(dest,'积分')
    old={}
    for cam,h in [('video0','a5dfcf162aad3806896d7830d853aaa819013e007825382ccedc1a6c0d4673a5'),
                 ('video2','20a645f78eeb52c9f7b37ff15ce1be9985a8cd58d6b092a768f10aaf267bcae6')]:
        root=V/'转向回环01'
        require(sha(root/(cam+'.csv'))==h,'prior flow')
        old[cam]=records(root,cam)
    bank={};rs=[]
    for r in records(dest,'片段'):
        e=r['event']
        ok={int(s['seq'])for s in pairs if s['event']==e and s['within']=='1'}
        side=[{int(s['seq'])for s in segments if s['event']==e and s['camera']==c and s['ok']=='1'}for c in old]
        allowed=both(ok,*side)
        t=np.array([int(s['board_ns']) for s in gyro if s['event']==e])
        w=np.degrees([float(s['wz'])for s in gyro if s['event']==e])
        for c in old:
            f=[s for s in images if s['event']==e and s['camera']==c]
            if e[0]=='D':
                for s in f[1:]:
                    p=old[c][int(s['seq'])]
                    require(s['board_ns']==p['board_ns'] and s['dx']==p['dx'] and s['blocks']==p['n'],'flow mismatch')
            b=np.array([int(s['board_ns'])for s in f])
            keep=np.array([int(s['seq']) in allowed for s in f[1:]])
            z=curve(t,w,b[:-1],b[1:])[:,keep]
            x=np.array([float(s['visual_deg'])for s in f[1:]])[keep]
            bank[e,c]=z,x
    for key in ['C','D']+[r['event'] for r in records(dest,'片段')]:
        data=[v for (e,c),v in bank.items() if e.startswith(key)]
        z=np.hstack([p[0]for p in data]);x=np.hstack([p[1]for p in data])
        rs.append(dict(event=key,paired=len(x)//2,intervals=len(x),**nomination(z,x)))
    table(dest/'同号敏感度.csv',rs)
if __name__=='__main__':run(Path(sys.argv[1]))

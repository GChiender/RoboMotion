"""Measured configurations only. Plane residuals do not prove real contact."""
from pathlib import Path
import sys
import csv
import numpy as np
from geometry import (bundle, build, read, native, sha, write, Support, aligned, MJ, HIPS, MS,
                      LIMBS, HERE, PREV, windows_checked)
from wheel_check import centers, residual
from experiment import observe


def main(src,out):
    old=src/'连续坐站核验'/'wheel_check.json'
    records=read(old)['records']
    robot,spec,cfg,study,p,index=bundle(src)
    fixed=read(out/'fixed.json')
    if sha(src/PREV/'index.json')!=fixed['previous_index_sha256']:
        raise ValueError('changed reference')
    models={}
    for tag in ('sr8','ref_rear','ref_all'):
        item=fixed['profiles'][tag]
        test=build(robot,spec,p,item)
        models[tag]=(Support(test.model),np.array(item['hip_ref_rad']))
    rows=[]
    heights=[]
    for name,run in records.items():
        meta,w=native(src,name)
        if run['input_sha256']!=meta['native_sha256'] or run['input_sha256']!=study['inputs'][name]:
            raise ValueError('wrong source')
        if name=='A':
            samples=[]
            for c,win in study['windows'].items():
                inp,_=windows_checked(meta,w,win)
                t,q,dq,quat=aligned(inp[5],win['release'])
                if c!='A0':
                    samples.append((c,'站姿保持',run[c],t+win['release'],q,quat))
                if c!='A1':
                    static=(t>=800*MS)&(t<1200*MS)
                    for tag,(support,bias) in models.items():
                        h=np.array([support.heights(x,y)[0] for x,y in zip(q[static],quat[static])])*1000
                        heights.append([c,tag,len(h),*np.median(h,axis=0),np.median(h[:,1]-h[:,3])])
        else:
            proof,inp=observe(w,meta,meta['anchors'][0],0)
            if inp is None or proof['issues']:
                raise ValueError('turn not eligible')
            t,q,dq,quat=aligned(inp[5],0)
            samples=[(name,k,run[k],t,q,quat) for k in ('pre','tail')]
        for case,phase,stats,t,q,quat in samples:
            a,b=stats['start_ns'],stats['stop_exclusive_ns']
            take=(t>=a)&(t<b)
            qq,uu=q[take],quat[take]
            if len(qq)!=stats['samples']:
                raise ValueError('wheel count changed')
            for tag,(support,bias) in models.items():
                physical=qq.copy()
                physical[:,HIPS]-=bias
                dist=residual(physical)
                if tag=='sr8':
                    np.testing.assert_allclose(np.median(dist),stats['median_mm'],atol=1e-7)
                spans=[]
                for x,y,expected in zip(qq,uu,centers(physical)):
                    h=support.heights(x,y)[2]
                    spans.append(np.ptp(h)*1000)
                    support.heights(x,np.array([0.,0.,0.,1.]))
                    discrepancy=abs(support.d.geom_xpos[support.wheel]-expected).max()
                    if discrepancy>1e-8:
                        raise ValueError('center mismatch')
                rows.append([case,phase,tag,len(qq),a,b,np.median(dist),np.median(spans),
                             stats['peak_leg_speed_rad_s']])
            print(case,phase,'centers / bottom span',np.array([r[-3:-1] for r in rows[-3:]]).round(3).T.tolist())
    report=dict(previous=sha(old),code=sha(Path(__file__)),wheel_check=sha(HERE.parent/'cycles'/'wheel_check.py'),
                frozen=sha(out/'fixed.json'),files={})
    for filename,header,data in [
        ('轮位几何.csv',['窗口','阶段','条件','状态帧','起点ns','终点不含ns','轮心平面RMS中位mm',
                    '四轮最低点极差中位mm','腿轴最大速率rad/s'],rows),
        ('静态高度差.csv',['窗口','条件','状态帧',*(x+'大腿相对腹底mm' for x in LIMBS),'后左减后右中位mm'],heights)]:
        file=out/filename
        with file.open('w',encoding='utf-8-sig',newline='') as f:
            csv.writer(f).writerows([header,*data])
        report['files'][filename]=dict(sha256=sha(file),rows=len(data))
    write(out/'几何核验.json',report)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

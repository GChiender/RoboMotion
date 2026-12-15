from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from . import stationary,contact_scan as c,matrix as m,verify
from .matrix import sha,write,load,require
from s2r_dispatch.collate import read,csv_out

def stable(root,out):
    result=[]
    for k,name,base in [('视场','视场复核','视场'),('新图','新图复核','新图/lens')]:
        for r in read(root/name/'任务.csv'):
            if r.get('method','lens')!='lens':continue
            p=root/base/'45/normal'/r['source']
            require(sha(p/'monitor.npz')==load(p/'monitor.json')['monitor'],'evidence')
            with np.load(p/'monitor.npz') as z:frames=z['stamps']
            for digits in (None,4,3,2):
                sensor=stationary.Repeated()
                first=None
                for t,at,x,y,_ in frames:
                    xy=[float(x),float(y)] if digits is None else [round(float(v),digits) for v in (x,y)]
                    if sensor.step(int(t),xy):
                        first=int(t)
                        break
                result.append(dict(site=r['site'],batch=k,strict=r['strict'],
                      precision='raw' if digits is None else str(digits),frames=len(frames),first=first,blocked=int(first is not None)))
    require(len(result)==320,'sample count')
    csv_out(out/'精度.csv',result)
    for group in ('raw','4','3','2'):
        items=[r for r in result if r['precision']==group and r['blocked']]
        print(group,len(items),sum(int(r['strict']) for r in items))

def experiment(job):
    out,cam,site,machine,maps,base=job
    with stationary.veto():
        entry=c.scan((out,cam,site,machine,240))
        row=c.audit((out,maps,cam,entry,base.parent/'途中'))
    path=entry['record']['row']['folder']
    old=base/'240/45/common'/path
    after=out/'240/45/common'/path
    prev=load(old/'monitor.json')
    new=load(after/'monitor.json')
    with np.load(old/load(old/'result.json')['name']/'trace.npz') as a,np.load(after/load(after/'result.json')['name']/'trace.npz') as b:
        k=new['first_alarm']//20
        require(new['alarm']=='constant_xy' and prev['release'] and k*20<prev['release'] and
              not row['restart'] and not b['command'][k:].any() and not b['requested'][k:].any(),'fault')
        for key in ('plant','mit','command','observations'):
            require(np.array_equal(a[key][:k],b[key][:k]),'prefix')
        row.update(before_restart=prev['release'],before_peak_request=float(np.max(abs(a['requested'][prev['release']//20:]))),
            before_peak_command=float(np.max(abs(a['command'][prev['release']//20:]))),
            new_alarm_ms=k*20,new_command_after=float(np.max(abs(b['command'][k:]))))
    return entry,row

def main(data,src,cam,prior,root):
    base=root/'同长对照'
    out=root/'坐标检查'
    maps,meta=m.routes.prepare(data,src,cam,prior)
    jobs=[(s,d) for s in ('P04','P42') for d in ('sr9','fit1')]
    folder=out/'240/45/common/common/bounded'
    out.mkdir()
    write(out/'冻结.json',dict(**meta,jobs=jobs,original=sha(base/'运行.json'),method=sha(Path(stationary.__file__)),
          script=sha(Path(__file__)),design=sha(m.TEST/'freeze.md'),scan=sha(Path(c.__file__))))
    (folder/'DW/ramp').mkdir(parents=True)
    write(folder/'地图.json',maps)
    with ProcessPoolExecutor(4) as pool:
        r=list(pool.map(experiment,[(out,cam,*k,maps,base) for k in jobs]))
    write(out/'运行.json',[x for x,_ in r])
    csv_out(out/'复验.csv',[v for x,v in r])
    stable(root,out)

if __name__=='__main__':main(*map(Path,sys.argv[1:]))

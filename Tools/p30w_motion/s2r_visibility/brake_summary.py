"""Join selections by episode, without regarding overlapping times or variants as independent trials."""
import csv,sys,json
from pathlib import Path
import numpy as np
from .brake_sim import e,NEED
from .brake_mix import FEATURES
def read(p):
    with p.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def run(out):
    result=[];axes=[];mix=[];partial=[]
    modes=['history_t00','per_axis_t00','per_axis_t20','history_t20']
    NEED(json.loads((out/'角速冻结.json').read_text())['best']==modes[2:],'selection')
    for group in ('dev','review'):
        part=out/('gyro_'+group)
        rows=read(part/'误差.csv')
        seq=read(part/'分段.csv')
        axis=read(part/'逐轴.csv')
        parts=read(out/group/'贡献.csv')
        for m in modes:
            sub=[r for r in rows if r['mode']==m]
            allax=[r for r in axis if r['mode']==m and r['band']=='all']
            NEED(len(sub)==4 and len(allax)==76,'coverage')
            reg=dict(group=group,mode=m)
            result.append(dict(**reg,**{k:sum(float(r[k])for r in sub) if k in ('first','later','clipped')
                    else np.mean([float(r[k])for r in sub]) for k in sub[0]if k not in ('case','mode')},
                    **{tag:sum(int(r['passed']) for r in allax if (r['axis'] in ('wx','wy','wz') if tag=='imu'
                    else 'foot' in r['axis'] if tag=='wheel_pass' else r['unit']=='rad'))for tag in ('leg_pass','wheel_pass','imu')}))
            for b in ('first','early','late','all'):
                rw=[r for r in seq if r['mode']==m and r['band']==b]
                partial.append(dict(**reg,band=b,**{k:np.mean([float(r[k])for r in rw])for k in ('gyro','wheel','leg','mit','mit_wheel','tilt_deg')}))
                for name in dict.fromkeys(r['axis'] for r in allax):
                    rr=[r for r in axis if r['mode']==m and r['band']==b and r['axis']==name]
                    axes.append(dict(**reg,band=b,axis=name,unit=rr[0]['unit'],rmse=np.mean([float(r['rmse'])for r in rr]),
                        peak=max(float(r['peak'])for r in rr),passed=sum(int(r['passed'])for r in rr),
                        **{k:np.mean([float(r[k])for r in rr])for k in rr[0] if k.startswith('mit_')and rr[0][k] and k!='mit_hits'}))
        for m in ('history','per_axis'):
            for band in ('second','early','late','later'):
                ss=[r for r in parts if r['mode']==m and r['metric']=='leg' and r['band']==band]
                total=sum(float(r['total'])for r in ss)
                mix.append(dict(group=group,mode=m,band=band,**{k:100*sum(float(r[k])for r in ss)/total for k in FEATURES}))
    for name,content in [('分段对照',partial),('各轴对照',axes),('归因',mix),('汇总',result)]:e.table(out/(name+'.csv'),content)
if __name__=='__main__':run(Path(sys.argv[1]))

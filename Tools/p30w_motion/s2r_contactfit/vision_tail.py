"""Score the same historical short windows after the prefix observer has run."""
from .vision_run import Path,sys,read,table,VIS,f,require,verify,offline
import numpy as np


def main(out):
    verify(out)
    prior=VIS/'转向约束01'
    require(f.digest(prior/'SHA256SUMS')=='d968b075bda25cd91d2478bc7e6792acbbe6d34ca2e384558219694c0964fbe0','prior')
    for line in (prior/'SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ',1)
        require(f.digest(prior/p)==h,'archive')
    rows=[]
    for batch in ('D1','D2'):
        for method in ('','轻量'):
            t=out/batch/method
            obs={int(a['seq']):a for a in read(t/'轨迹.csv')}
            scored={int(a['seq']):a for a in read(t/'评分.csv')}
            for endpoint in read(prior/batch/'同点.csv'):
                if endpoint['phase']!='tail':continue
                a,b=int(endpoint['i']),int(endpoint['j'])
                keys=list(range(a+1,b+1))
                good=[k for k in keys if obs[k]['state']=='observed']
                total=float(sum(float(obs[k]['da']) for k in good)) if good==keys else None
                matches=sum(int(obs[k]['consistent']) for k in keys)
                row=dict(batch=batch,method=method or '稠密',event=endpoint['event'],start=a,stop=b,n=b-a,
                    observed=len(good),consistent=matches,increment=total,
                    imu=float(endpoint['imu']),direct=float(endpoint['visual']),
                    sr9=float(endpoint['sr9']),joint=float(scored[b]['leg'])-float(scored[a]['leg'])
                       if scored[b]['origin'] and scored[b]['origin']==scored[a]['origin'] else None)
                leg,=[v for v in read(prior/'轮腿/余转.csv') if v['event']==endpoint['event'] and v['source']=='real']
                row['joint_direct']=float(leg['yaw'])
                rows.append(row)
                print(row)
    table(out/'收尾对照.csv',rows)


if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]))

"""Independent replay check of all D2 suffix discrepancies, after the parameter freeze."""
from pathlib import Path
import sys,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_station.drive_stream import rollout,real,require,fingerprint,MS
from s2r_station.drive_math import SCORE


def pooled(first,whole,field,n0,n1):
    a=float(first[field])
    b=float(whole[field])
    return np.sqrt((n1*b*b-n0*a*a)/(n1-n0))


def verify(job):
    folder,arm=job
    case=Path(folder)
    lock=json.loads((case/'冻结.json').read_text())
    require(json.loads((case/'复核.json').read_text())['lock']==real.sha(case/'冻结.json'),'freeze')
    mm=0. if arm=='base' else lock['selected_mm']
    def rows(train,table):
        label='D1' if train else 'D12'
        file=(('标定' if train else '')+table+'.csv')
        return [x for x in real.load_rows(case/file)
                if x['sequence']==label and x['arm']==arm and float(x['mm'])==mm]
    [first]=rows(True,'全程')
    [whole]=rows(False,'全程')
    n0,n1=int(first['observations']),int(whole['observations'])
    require(first['prefix_sha']==whole['prefix_sha'] and int(first['start_ns'])==int(whole['start_ns'])
            and int(first['end_ns'])==lock['end_ns'] and 0<n0<n1,'matched prefix')
    r,a,windows,z,tr,_=rollout('D12',arm,mm)
    tr.check()
    for k,j in [('state_sha','history'),('mit_sha','mit')]:
        require(fingerprint(z[j])==whole[k],'rerun')
    t=a['t']
    state=z['history'][::40]
    o=real.score.aligned(r,dict(t=t,axes=a['names'],tick=z['tick'],x=state,mit=z['mit']))
    use=t>lock['end_ns']
    require(sum(use)==n1-n0 and t[use][0]==lock['end_ns']+20*MS,'disjoint')
    err=np.c_[o['sim']-o['actual'],o['gyro']][use]
    control=np.c_[err,o['yaw'][use],o['tilt'][use]]
    results=[]
    for i,(before,total) in enumerate(zip(rows(True,'逐轴'),rows(False,'逐轴'),strict=True)):
        require(before['axis']==total['axis'],'match names')
        v=err[:,i]
        check=pooled(before,total,'rmse',n0,n1)
        np.testing.assert_allclose(real.rms(v),check,atol=1e-11,rtol=0.)
        results.append(dict(arm=arm,mm=mm,start=t[use][0],end=t[-1],count=sum(use),key=total['axis'],
             unit=total['unit'],rmse=real.rms(v),peak=max(abs(v)),from_sum=check))
    for key,x,unit in zip(SCORE,[err[:,:12],err[:,12:16],err[:,15],err[:,16:],control[:,20],control[:,19]],
                            ['rad','rad/s','rad/s','rad/s','deg','deg'],strict=True):
        check=pooled(first,whole,key,n0,n1)
        np.testing.assert_allclose(real.rms(x),check,atol=1e-11,rtol=0.)
        results.append(dict(arm=arm,mm=mm,start=t[use][0],end=t[-1],count=sum(use),key=key,
             unit=unit,rmse=real.rms(x),peak=np.max(abs(x)),from_sum=check))
    require(len(results)==25,'channels')
    return results


if __name__=='__main__':
    folder=Path(sys.argv[1])
    with ProcessPoolExecutor(2) as pool:
        pairs=list(pool.map(verify,[(folder,arm) for arm in ('base','local')]))
    real.table(folder/'后段核验.csv',sum(pairs,[]))
    print('MATCH D2 suffix 2 x 25',flush=True)

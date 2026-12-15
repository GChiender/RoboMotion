"""Independent lower bound and recovery checker. No motion code dependencies."""
import csv,sys,math,hashlib,json
from pathlib import Path
import numpy as np


def bounds(xy,scene):
    # Signed wall distance plus point-to-rectangle distance using center and extents.
    extent=np.array(scene['size'])/2
    radius=np.min(extent-np.abs(xy-extent),axis=1)
    for box in scene['boxes']:
        p,q=np.asarray(box[:2]),np.asarray(box[2:4])
        delta=np.maximum(np.abs(xy-(p+q)/2)-(q-p)/2,0.)
        radius=np.minimum(radius,np.sqrt((delta**2).sum(axis=1)))
    step=np.sqrt(((xy[1:]-xy[:-1])**2).sum(axis=1))
    return float(((radius[:-1]+radius[1:]-step)*.5).min()),float(radius.min())


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def need(condition):
    if not condition:raise AssertionError('archive mismatch')


def run(base,out):
    trials=read(out/'逐圈.csv');parts=read(out/'逐段.csv');arrivals=read(out/'三点与返程.csv')
    rooms=json.loads((out/'地图.json').read_text())
    report=[]
    for r in trials:
        trace=base/r['trace'];review=trace.with_name('review.json')
        need(sha(trace)==r['trace_sha'] and sha(review)==r['review_sha'])
        scene=rooms[r['layout']]
        with np.load(trace,allow_pickle=False) as f:
            xy=np.concatenate((f['warm'][:,:2],f['plant'][:,:2]))
        lo,hi=bounds(xy,scene)
        need(lo-1.e-9<=float(r['center_m'])<=hi+1.e-9)
        same=[s for s in parts if s['run']==r['run']]
        landing=[s for s in arrivals if s['run']==r['run']]
        need(len(same)==int(r['tasks'])+1 and len(landing)==4)
        start=-3180
        for s in same:
            need(start==int(s['first_ms']))
            start=int(s['end_ms'])
            j=float(s['at_ms'])/20.+159
            k=min(int(j),len(xy)-2)
            a=xy[k]+(j-k)*(xy[k+1]-xy[k])
            need(math.dist(a,[float(s['x_m']),float(s['y_m'])])<1.e-8)
            _,point=bounds(np.array([a,a]),scene)
            need(abs(point-float(s['center_m']))<1.e-8)
        need(start==(len(xy)-160)*20)
        for row,target in zip(landing,scene['points']+[scene['start']]):
            j=int(row['ms'])//20+159
            need(abs(math.dist(xy[j],target)*1000.-float(row['err_mm']))<1.e-7)
            need(row['ms']==same[int(row['step'])]['end_ms'])
        need(landing[-1]['ms']==r['end_ms'])
        report.append(dict(run=r['run'],segments=len(same),lower_m=lo,upper_m=hi,
                      exact_m=float(r['center_m']),upper_minus_exact_mm=(hi-float(r['center_m']))*1000))
    print('validated',len(report),'lower min',min(r['lower_m'] for r in report),
          'largest sample overestimate mm',max(r['upper_minus_exact_mm'] for r in report))
    with (out/'独立下界.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(report[0]));writer.writeheader();writer.writerows(report)


if __name__=='__main__':run(Path(sys.argv[1]),Path(__file__).parent/sys.argv[2])

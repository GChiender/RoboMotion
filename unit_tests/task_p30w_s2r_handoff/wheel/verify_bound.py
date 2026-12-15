from pathlib import Path
import csv,numpy as np,sys,json,hashlib
def read(path):
    with path.open(encoding='utf-8-sig')as stream:return list(csv.DictReader(stream))
def check(root):
    table=read(root/'首拍下界.csv')
    n=0
    worst=0.
    for stage in ['开发','复验']:
        for row in read(root/stage/'轨迹.csv'):
            file=root/stage/row['file']
            assert hashlib.sha256(file.read_bytes()).hexdigest()==row['sha256']
            with np.load(file)as z:
                truth=z['truth'][:,0,12:,1]
                allvel=z['velocity'][:,:,:,0:41]
                for tag in table:
                    if tag['segment']!=row['segment']:continue
                    width=int(tag['support_ms'])
                    m=list(z['models']).index(tag['model'])
                    same=(np.abs(allvel[:,m]-allvel[:,m,:1]).max((1,2,3))==0).sum()
                    assert same==int(tag['invariant_windows'])
                    d=allvel[:,m,0,40-2*width:]-truth[:,None]
                    # Minimum distance to zero, separately for values above and below truth.
                    pos=d.min(1)
                    neg=(-d).min(1)
                    dist=np.maximum(0.,np.maximum(pos,neg)-130/65536)
                    if tag['axis']!='all':dist=dist[:,list(z['axes'][12:]).index(tag['axis'])]
                    assert int(tag['over_015'])==(dist>.15).sum()
                    worst=max(worst,abs(float(tag['lb_rmse'])-(dist**2).mean()**.5))
                    n+=1
    print('envelope',n,worst)
    assert worst<1.e-12 and n==len(table)==720
    design=json.loads((root/'设计.json').read_text())
    assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==h for k,h in design['code'].items())
if __name__=='__main__':check(Path(sys.argv[1]))

"""Package a read-only interactive trace viewer with no remote dependencies."""
import sys,json,gzip,base64
from pathlib import Path
import numpy as np

labels={'v5':'全身 · 接近过程纠偏','v4':'全身 · 已弃用的原地修正','v3':'全身 · 末段横移衰减','v2':'全身 · 原横移修正'}
def read(p):return json.loads(p.read_text())
def build(root,destination):
    runs=root/'调度验证_v1'
    labels.update({k:'简化 · '+v for k,v in read(runs/'inputs.json')['cases'].items()})
    data=[]
    for d in [*sorted(runs.glob('P??')),*sorted((root/'新图复验').glob('P??'))]:
        extra=d.parent.name=='新图复验'
        s=read(d/'map.json')
        item={k:s[k] for k in ['id','name','family','challenge','boxes','size','start','points']}
        item['planned']=[s['start']]+sum(s['legs'],[])
        item['runs']={}
        for mode in (['v5'] if extra else labels):
            sid=s['id']
            body=mode in ('v2','v3','v4','v5')
            folder=root/('全身调度_'+mode) if body else d
            if extra:folder=d.parent/'v5'
            with gzip.open(folder/(sid+('' if body else '-'+mode)+'.json.gz')) as f:record=json.load(f)
            r=record['result']
            images=r['images'] if body else r['observations']
            readings=[[im['ms']/1000,im['station'],im.get('predicted',im.get('result')),
                       base64.b64encode((folder/im['file']).read_bytes()).decode()] for im in images]
            if body:
                z=np.load(folder/(sid+'.npz'))['plant'][9::10]
                w,x,y,q=z[:,3:7].T
                heading=np.arctan2(2*(w*q+x*y),w*w+x*x-y*y-q*q)
                pos=np.column_stack([z[:,:2],heading,np.linalg.norm(z[:,7:9],axis=1)])
            else:pos=np.asarray([p[1:5] for p in record['trace'][9::10]])
            poses=np.round(np.vstack([[*s['start'],0,0],pos]),3).tolist()
            log=[]
            for e in record['events']:
                summary=[e['status'],e['reason'],e['index']+1,e['action']['skill']]
                if not log or summary!=log[-1][1:]:
                    log.append([e['ms']/1000,*summary])
            item['runs'][mode]=dict(poses=poses,events=log,lamps=readings,ok=r['passed'],complete=r['complete'],
                 actions=len(record['tasks']),count=r.get('accepted',r['receipts']),trigger=r['trigger_ms'],stop=r['stop_ms'],
                 reason=r['reason'],end=r['home_error'] if body else r['home_error_m'])
        data.append(item)
    assert len(data)==36
    js=json.dumps([labels,data],ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    html=Path(__file__).with_name('viewer.html').read_text()
    with destination.open('x') as f:f.write(html.replace('/*DATA*/',js))
if __name__=='__main__':build(*map(Path,sys.argv[1:]))

"""Portable replay page. All branch scores and path positions come from the sealed archive."""
from pathlib import Path
import sys,json
from .source import HERE,read,require
def render(src):
    e=src/'评估'
    maps=json.loads((e/'地图.json').read_text())
    def tag(x):return x['site']+'-'+x['mode']
    data={tag(x):dict(x,track=[],inspections=[],reviews=[],stop=None) for x in read(e/'工单.csv')}
    for x in read(e/'轨迹.csv'):
        data[tag(x)]['track'].append([int(x['ms']),float(x['x']),float(x['y']),float(x['yaw']),int(x['version'])])
    for x in read(e/'回执.csv'):
        if x['skill']!='navigate':data[tag(x)]['inspections'].append(x)
    for x in read(e/'识别.csv'):data[tag(x)]['reviews'].append(x)
    for x in read(e/'制动.csv'):data[tag(x)]['stop']=x
    for key,r in data.items():
        stop=r['stop']
        if not stop:continue
        d=json.loads((src/'实跑'/key.replace('-','_')/'log.json').read_text())
        import numpy as np
        with np.load(src/'实跑'/key.replace('-','_')/'trace.npz',allow_pickle=False) as z:
            c=z['control']
            q=z['state']
            times={row[0]:row for row in r['track']}
            for t in (int(stop['trigger']),int(stop['request']),int(stop['request'])+int(stop['sustained_ms']),int(stop['resume_ms'])):
                if t<0:continue
                sample=q[(t+3200)//20]
                times[t]=[t,float(sample[0]),float(sample[1]),float(sample[-1]),0]
            r['track']=[times[t] for t in sorted(times)]
            j=(d['trigger']+3200)//20
            r['speeds']=[[int(c[i,0]),round(float(np.linalg.norm(c[i,2:4])),5),round(float(np.linalg.norm(q[i,7:9])),5)]
                         for i in range(j-10,min(j+240,len(c)))]
    blob=json.dumps([maps,data],ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    return Path(__file__).with_name('viewer.html').read_text().replace('__INPUT__',blob)
if __name__=='__main__':
    page=HERE/'动态复核.html'
    text=render(Path(sys.argv[1]))
    if page.exists():require(text==page.read_text(),'render')
    else:
        with page.open('x') as f:f.write(text)
    print(page)

"""Independently regrade newly completed sites. Each audit uses an isolated process."""
from pathlib import Path
import json,sys
from .assess import group,save
from .design import IDS,ARMS,HERE,require,sha,load

def audition(site):
    require(site in IDS,'unregistered')
    source=HERE/'试验'
    evidence=group(source,site,True)
    record=dict(site=site,source=sha(Path(__file__).with_name('assess.py')),criteria=sha(Path(__file__).with_name('closure.py')),
                traces=[v['trace'] for v in evidence[1]],evidence=evidence)
    with (HERE/'三组重评'/(site+'.json')).open('x') as f:print(json.dumps(record,allow_nan=False,ensure_ascii=False),file=f)
    print('VERIFIED',site,evidence[0]['rejected'])

def merge():
    data=[]
    for site in IDS:
        d=load(HERE/'三组重评'/(site+'.json'))
        require(d['site']==site and d['source']==sha(Path(__file__).with_name('assess.py'))
            and d['criteria']==sha(Path(__file__).with_name('closure.py')),'changed version')
        for arm,r,pin in zip(ARMS,d['evidence'][1],d['traces'],strict=True):
            base=HERE/'试验'/arm/'ok'/site
            require(r['arm']==arm and r['trace']==pin==sha(base/r['source']) and
                sha(base/'核验/单穿.csv')==r['score'],'changed run')
        data.append(d['evidence'])
    save(HERE/'巡检',data)

if __name__=='__main__':
    if len(sys.argv)>1:audition(sys.argv[1])
    else:merge()

"""Self-contained comparison of the six observation inputs."""
from pathlib import Path
import json,sys,math,csv
from .plant import HERE,require

def render(base):
    data={}
    for rel,label in [('信号/试验',''),('前史/修正信号','修正')]:
        with (base/(rel+'.csv')).open(encoding='utf-8-sig') as fd:
            for r in csv.DictReader(fd):
                name=r['clip']+label
                panel=data.setdefault(name,{})
                mask=int(r['mask'])
                require(0<=mask<64 and mask not in panel,'mask')
                panel[mask]=[float(r['peak_deg']),float(r['first_s'] or 0),int(r['matches']),
                             int(r['updates']),float(r['prefix_peak_deg'])]
    require(set(data)=={'D7','D9','C184','C184修正'} and all(len(v)==64 for v in data.values()),'coverage')
    return Path(__file__).with_suffix('.html').read_text().replace('%%DATA%%',json.dumps(data,allow_nan=False,sort_keys=True))

if __name__=='__main__':
    html=render(HERE)
    page=HERE/'信号对照.html'
    if sys.argv[1]=='verify':
        require(html==page.read_text(),'changed view')
        print('MATCH viewer')
    elif sys.argv[1]=='build':
        with page.open('x') as fd:fd.write(html)
    else:raise ValueError('mode')

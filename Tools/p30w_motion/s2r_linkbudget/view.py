"""An offline timing and mission explorer with the scores embedded, no image data."""
import json,sys
from pathlib import Path
from .trial import HERE
from s2r_gapstudy.review import read,require
def render(root):
    cuts={}
    for r in read(root/'诊断/相位.csv'):
        cuts.setdefault(r['mode'],[]).append([int(r[k]) for k in ('start_ns','end_ns','errors')])
    data={r['mode']:{k:int(r[k]) if r[k] else None for k in ('open_tick','first_timeout','bad','clean_ns','min_slack')} for r in read(root/'诊断/汇总.csv')}
    require(len(data)==len(cuts)==10 and all(cuts[k][0][2]==d['bad'] for k,d in data.items()),'handover')
    sites={}
    for r in read(root/'巡检/执行.csv'):
        sites[r['site']]=[r['mode'],int(r['visits']),float(r['home_mm']),float(r['home_deg']),int(r['checked'])]
    for r in read(root/'边界/迟到.csv'):
        sites[r['site']].extend([float(r['travel_mm']),float(r['yaw_deg']),int(r['zero_ms']),float(r['vxy']),float(r['omega'])])
    require(len(sites)==32 and all(len(s)==10 for s in sites.values()),'sites')
    payload=json.dumps(dict(scores=data,cuts=cuts,rooms=sites),separators=(',',':'),allow_nan=False)
    return Path(__file__).with_suffix('.html').read_text().replace('%%PAYLOAD%%',payload.replace('<','\\u003c'))
if __name__=='__main__':
    page=HERE/'巡检时限.html'
    text=render(HERE)
    if sys.argv[1]=='build':
        with page.open('x') as f:f.write(text)
    elif sys.argv[1]=='verify':require(page.read_text()==text,'page mismatch')
    else:raise ValueError('mode')

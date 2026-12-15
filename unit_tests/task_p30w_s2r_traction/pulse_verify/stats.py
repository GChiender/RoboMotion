import json,csv,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
scans=json.loads((root/'clock.json').read_text())['scans']
rows=list(csv.DictReader((root/'peak.csv').open()))
idx={(r['source'],r['model'],r['joint'],r['channel']):r for r in rows}
def v(r,k):return float(r[k])
print('sums',[(k,sum(r[k] for r in scans)) for k in ['samples','release','kept','delayed_host','windows']])
print('skip',[(k,sum(r['skip'][k] for r in scans)) for k in ['partial','cross','later']])
print('change range',min(r['min_interval_ms'] for r in scans),max(r['max_interval_ms'] for r in scans))
print('max error Δy',max(r['max_abs_error'] for r in scans),'median dt half error',max(v(r,'half_ms_error') for r in rows))
print('n',len(rows),'median endpoint-midpoint',np.median([v(r,'peak_ms')-v(r,'midpoint') for r in rows]))
def match(r,model=None,ch=None):
    return idx[r['source'],model or r['model'],r['joint'],ch or r['channel']]
def pick(r):
    return v(r,'projection')>v(r,'prior')
def q(a):
    return np.round(np.quantile(a,[0,.5,1]),3).tolist() if len(a) else []
for ch in ['torque','velocity']:
    for part in ['foot','hip','thigh','calf','leg']:
        r=[z for z in rows if z['model']=='measured' and z['channel']==ch and
           (part in z['joint'] or (part=='leg' and 'foot' not in z['joint']))]
        for model in ['measured','sr9','contact']:
            z=[match(i,model) for i in r]
            d=np.array([v(i,'peak_ms')-v(j,'peak_ms') for i,j in zip(z,r)])
            good=np.array([pick(i) and pick(j) for i,j in zip(z,r)])
            split=np.array([abs(int(i['first_bin'])-int(i['last_bin'])) for i in z])
            print(ch,part,model,'n',len(z),'median',round(np.median([v(i,'peak_ms') for i in z]),3),
                'nonpos',sum(v(i,'projection')<=0 for i in z),'prior>=post',sum(not pick(i) for i in z),
                'shift>=2bin',sum(split>=2),'n_pair',sum(good),'Dpeak',q(d),'absDpeak',q(abs(d)),'on pairs',q(abs(d[good])))
for s in sorted({z['source'] for z in rows}):
    for model in ['measured','sr9','contact']:
        vels=[z for z in rows if z['source']==s and z['model']==model and z['channel']=='velocity' and 'foot' in z['joint']]
        taus=[match(z,ch='torque') for z in vels]
        med=lambda r:np.median([v(z,'peak_ms') for z in r])
        print(s,model,'wheel torque Δ',round(med(taus),3),'vel Δ',round(med(vels),3),'v-t',round(med(vels)-med(taus),3))

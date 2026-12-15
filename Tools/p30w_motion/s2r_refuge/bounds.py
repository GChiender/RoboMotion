"""Classify arrival refusals separately from review during subsequent inspection."""
import csv,json,sys,hashlib
from pathlib import Path
from .atlas import ROOT,read

def explain():
    out=[]
    for r in read(ROOT/'main/核验/任务.csv'):
        trace=ROOT/'main'/r['source']
        f=trace.with_name('review.json')
        doc=json.loads(f.read_text())
        if doc['reason']!=r['reason']:raise ValueError('reason')
        refusal=next((e for e in doc['events'] if e['local_fault']),None)
        for i,item in enumerate(doc['geometry']):
            x=item['result']
            pos=(x['error_m']+x['position_pad_m'])*1000
            ang=x['error_deg']+x['yaw_pad_deg']
            if x['allow']!=(pos<=80 and ang<=5):raise ValueError('unexplained')
            last=i==len(doc['geometry'])-1
            out.append(dict(site=r['site'],kind=r['kind'],ms=item['ms'],admitted=int(x['allow']),
                position_mm=x['error_m']*1000,position_pad_mm=1000*x['position_pad_m'],position_margin_mm=80-pos,
                yaw_deg=x['error_deg'],yaw_pad_deg=x['yaw_pad_deg'],yaw_margin_deg=5-ang,
                reason=doc['reason'] if last else '',fault_ms=refusal['ms'] if last and refusal else '',
                fault_action=refusal['action']['skill'] if last and refusal else '',
                final_event_deg=doc['events'][-1]['ed'] if last else '',
                evidence=str(f.relative_to(ROOT/'main')),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    if len(out)!=3608 or sum(not v['admitted'] for v in out)!=5 or sum(v['fault_ms']!='' for v in out)!=6:
        raise ValueError('counts')
    return out

if __name__=='__main__':
    records=explain()
    with Path(sys.argv[1]).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(records[0]))
        writer.writeheader()
        writer.writerows(records)

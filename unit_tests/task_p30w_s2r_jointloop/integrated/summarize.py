from pathlib import Path
from collections import Counter
import sys,csv,numpy as np
from s2r_traction.halls import layouts,verify
from s2r_recheck.rotate import csv_out
from s2r_contact.catalog import read,require
out=Path(sys.argv[1])
files=out/'复核'
groups=read(files/'逐次.csv')
reviews=read(files/'回执.csv')
restarts=read(files/'恢复.csv')
rooms=verify(layouts())
trips=[]
for r in rooms:
    pair=[x for x in groups if x['scene']==r['layout'] and x['mode']=='clean']
    require(len(pair)==2,'missing')
    for x in pair:
        require(int(x['steps'])==r['tasks'],'expected steps')
        g=x['group']
        n=x['name']
        hits=[u for u in reviews if u['group']==g and u['name']==n and u['accepted']=='1']
        worst=max([float(u['m']) for u in hits],default=None)
        trips.append(dict(**r,model=x['model'],duration_s=int(x['duration_ms'])/1e3,reason=x['reason'],
            panels=x['panels'],alarms=x['alarms'],ack=x['ack'],worst_m=worst,stop_ms=x['stop_ms'],
            excursion_mm=x['excursion_mm'],peak_nm=x['peak_nm'],over60_steps=x['over60_steps'],
            path=g+'/'+n+'/trace.npz'))
print(len(rooms),sum(r['length_m'] for r in rooms),len({r['family'] for r in rooms}))
for tag,rows in [('flat',[r for r in groups if r['mode']=='clean']),('stress',[r for r in groups if r['mode']=='pulse']),
              ('mid',[r for r in groups if r['chunk']]),('all',groups)]:
    print(tag,Counter(r['reason'] for r in rows))
    print('sum',[(k,round(sum(float(r[k] or '0') for r in rows),3)) for k in ['ack','alarms','panels','bad_resume','restarts','false_ack','final_still','over60_steps','unsafe','duration_ms']])
    print('range',[(k,np.round([min(v),max(v)],4).tolist())for k in ['excursion_mm','stop_ms','first_zero_ms','peak_nm','brake_nm','onset_speed'] if (v:=[float(r[k]) for r in rows])])
    print('rejects',[(r['name'],r['issue']) for r in rows if r['issue'] or r['collision'] or r['false_ack']!='0' or r['bad_resume']!='0'])
print('over',[(r['name'],r['peak_nm'],r['over60_steps']) for r in groups if float(r['over60_steps'])>0][:16])
print('restarts',len(restarts),min(int(x['duration_ms'])for x in restarts),min(int(x['since_exit_ms'])for x in restarts))
for tag,rr in [('flat',[r for r in reviews if r['group']in('main','扩展/main')]),('all',reviews)]:
    print(tag,len(rr),Counter((r['reason'],r['pass_window']) for r in rr if r['accepted']=='0'))
    print([(k,max(float(s[k])for s in rr if s['accepted']=='1')) for k in ['m','deg','m_s','rad_s']])
print('mid',Counter((x['veto_ms'],x['first_person']) for x in groups if x['chunk']))
csv_out(out/'48图双模型.csv',trips)

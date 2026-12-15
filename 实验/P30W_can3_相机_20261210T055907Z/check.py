import json,sys,pathlib
src=pathlib.Path(sys.argv[1])
d={}
for r in (src/'can-samples.txt').read_text().splitlines():
 if not r.startswith('[{'):continue
 for a in json.loads(r):
  name=a['ifname']
  if name not in ['can2','can3']:continue
  l=a['linkinfo']; s=l['info_xstats']; v=l['info_data']
  d.setdefault(name,[]).append([v['state'],v['berr_counter']['tx'],v['berr_counter']['rx'],s['error_warning'],s['error_passive'],s['bus_off'],a['stats64']['rx']['packets'],a['stats64']['tx']['packets']])
for name,rows in d.items():
 print(name,'state TXerr RXerr warn passive bus_off RX TX',*rows,sep='\n')
 print('change warn passive bus_off RX TX',[b-a for a,b in zip(rows[0][3:],rows[-1][3:])])
assert len(d)==2 and len(d['can3'])>=2
for name,rows in d.items():
 assert not any(r[0]=='ERROR-PASSIVE' for r in rows) and rows[0][4]==rows[-1][4], name+' error-passive'

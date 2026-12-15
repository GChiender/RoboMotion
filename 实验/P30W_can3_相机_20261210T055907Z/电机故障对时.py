import re,datetime as dt, json,sys,collections,subprocess,tarfile,bisect
from pathlib import Path
zone=dt.timezone(dt.timedelta(hours=8))
def epoch(s):return int(dt.datetime.fromisoformat(s).replace(tzinfo=zone).timestamp()*1000)
def iso(ms):return dt.datetime.fromtimestamp(ms/1000,zone).isoformat(timespec='milliseconds')
faults=json.loads(Path('历次电机故障.json').read_text())['rows']
pmu=[]
with subprocess.Popen(['zstd','-qdc','历史记录/p.tar.zst'],stdout=subprocess.PIPE) as proc:
 with tarfile.open(fileobj=proc.stdout,mode='r|') as f:
  for m in f:
   if 'battery_' not in m.name:continue
   for line in f.extractfile(m):
    if not line.startswith(b'record_time_ns='):continue
    v=dict(re.findall(rb'data\.(\w+)=([^ ]+)',line))
    if not all(key in v for key in (b'sample_time_ns',b'soc_percent',b'pack_voltage_v',b'error_code',b'present',b'stale')):continue
    if not json.loads(v[b'present'])[0] or v[b'stale']!=b'false':continue
    pmu.append((int(v[b'sample_time_ns'])//1000000,*[json.loads(v[k])[0] for k in [b'soc_percent',b'pack_voltage_v',b'error_code']],m.name))
pmu.sort();stamp=[x[0] for x in pmu];audit=[]
for logfile,s,j,code,_ in faults:
 t=epoch(s); i=bisect.bisect_right(stamp,t)-1
 row=dict(hwi=logfile,time=s,joint=j,code=code)
 if i>=0 and 0<=t-stamp[i]<=3000:
  n,soc,volts,error,name=pmu[i];row.update(battery_log=name,battery_time=iso(n),age_ms=t-n,soc_pct=soc,V=volts,BMS_error=error)
 audit.append(row)
 print(s,j,round(row.get("V",0),3),round(row.get("soc_pct",0),3),row.get('BMS_error'),row.get('age_ms'))
Path('电机故障与电池对时.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
print('battery messages',len(pmu))

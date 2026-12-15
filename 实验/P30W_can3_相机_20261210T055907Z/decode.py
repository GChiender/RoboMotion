import sys,gzip,json,os,math,statistics,collections,datetime
import latentos.codec as c
from pathlib import Path
headers={v._CODEC_HEADER:v for name in dir(c) if hasattr((v:=getattr(c,name)),'_CODEC_HEADER')}
def conv(v):
 if hasattr(v,'__slots__'):return {k:conv(getattr(v,k)) for k in v.__slots__}
 if isinstance(v,(tuple,list)):return [conv(x) for x in v]
 if isinstance(v,bytes):return v.hex()
 return v
def readfile(base):
 with gzip.open(Path(base)/'telemetry.jsonl.gz','rt') as f:
  for line in f:
   t,m,k,h=json.loads(line)
   b=bytes.fromhex(h)
   C=headers.get(b[:16])
   if C is None:raise ValueError((k,b[:16].hex()))
   a=C.decode(b)
   yield t,m,k,a

import csv,re,contextlib
from statistics import mean
root=Path(sys.argv[1]);os.chdir(root)
def iso(n):return datetime.datetime.fromtimestamp(n/1e9,datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='milliseconds')
def save(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
def rpy(v):
 x,y,z,w=v[-4:]
 return [math.degrees(i) for i in [math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),math.asin(max(-1,min(1,2*(w*y-z*x)))),math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))]]
def av(v):return [mean(z) for z in zip(*v)]
def stats(v):return [min(v),mean(v),max(v),v[-1]]
def imux(a):return tuple(getattr(getattr(a,k),v) for k,axes in [('acceleration','xyz'),('angular_velocity','xyz'),('quaternion','xyzw')] for v in axes)
def joints(a):
 for i,name in enumerate(a.joint_name):
  yield [name]+[getattr(a,f)[i] for f in a.__slots__[4:]]
def csvout(d,name,fields,stack):
 f=stack.enter_context((d/name).open('w',encoding='utf-8-sig',newline=''));w=csv.writer(f);w.writerow(['send_time_ns','rx_unix_ns','rx_mono_ns']+fields);return w
def section(folder):
 d=Path(folder); meta=json.loads((d/'channels.json').read_text());assert not meta['omitted']
 data=collections.defaultdict(list);imu=[];motors=collections.defaultdict(list);cmds=collections.defaultdict(list);vel=[];last={};powers=[];p0=[];p1=[];sta=collections.defaultdict(list)
 with contextlib.ExitStack() as stack:
  out=stack.enter_context(gzip.open(d/'decoded.jsonl.gz','wt',compresslevel=3))
  wi=csvout(d,'imu.csv','ax_m_s2 ay_m_s2 az_m_s2 wx_rad_s wy_rad_s wz_rad_s qx qy qz qw roll_deg pitch_deg yaw_deg'.split(),stack)
  wm=csvout(d,'joint_state.csv','joint position_rad velocity_rad_s effort_Nm motor_temp_C pcb_temp_C state_num err_num heart'.split(),stack)
  wc=csvout(d,'joint_target.csv','joint position_rad velocity_rad_s effort_Nm stiffness damping max_effort_Nm heart'.split(),stack)
  wv=csvout(d,'velocity.csv','vx_m_s vy_m_s yaw_rad_s'.split(),stack)
  for t,m,k,a in readfile(d):
   obj=conv(a); n=a.send_time_ns
   assert a.schema_version==a.SCHEMA_VERSION
   data[k].append((n,m));last[k]=obj
   out.write(json.dumps([t,m,k,obj],ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
   if k=='latentos/imu':
    v=imux(a);imu.append(v+tuple(rpy(v)));wi.writerow([n,t,m,*imu[-1]])
   if k in ('latentos/joint_state','latentos/joint_command_mit'):
    assert a.joint_num==len(set(a.joint_name))==16
    for f in a.__slots__[4:]:assert len(getattr(a,f))==16
    target=k.endswith('mit')
    for vals in joints(a):
     (cmds if target else motors)[vals[0]].append(vals[1:]);(wc if target else wm).writerow([n,t,m,*vals])
   if k=='latentos/mc/se2_velocity_command':
    vel.append((a.x,a.y,a.yaw));wv.writerow([n,t,m,*vel[-1]])
   if k=='latentos/pmu/battery':powers.append(obj)
   if k=='latentos/pmu/status':p0.append(obj)
   if k=='latentos/pmu/summary':p1.append(obj)
   if k.startswith('latentos/main/') and k.endswith('/status'):sta[k].append([a.current_group,a.target_group,a.is_transitioning,a.health_state,a.worker_exception_count,a.last_error_code])
 assert meta['frames']=={k:len(v) for k,v in data.items()}
 streams={}
 for k,v in data.items():
  n,m=zip(*v); ds=[(b-a)/1e6 for a,b in zip(n,n[1:])];dr=[(b-a)/1e6 for a,b in zip(m,m[1:])]
  streams[k]={'count':len(v),'first':iso(n[0]),'last':iso(n[-1]),'rate_hz':(len(n)-1)*1e9/(n[-1]-n[0]) if n[-1]>n[0] else None,'max_tx_ms':max(ds,default=None),'max_rx_ms':max(dr,default=None),'nonincreasing':sum(x<=0 for x in ds)}
 report={'streams':streams,'samples':sum(map(len,data.values())),'imu_unique':len(set(q[:10] for q in imu)),'imu_axes':[stats(v) for v in zip(*imu)],'imu_norm':stats([math.hypot(*v[:3]) for v in imu]),'motors':{},'vel_axes':[stats(v) for v in zip(*vel)],'states':{k:list(map(list,set(map(tuple,v)))) for k,v in sta.items()},'power':{'battery':powers,'pmu_status':p0,'summary':p1}}
 for key,rows in motors.items():
  cols=list(zip(*rows))
  report['motors'][key]={'count':len(rows),'unique':len(set(tuple(r[:3]) for r in rows)),'stats':[stats(x) for x in cols[:5]],'max_abs_velocity':max(map(abs,cols[1])),'state':sorted(set(cols[5])),'err':sorted(set(cols[6])),'heart':sorted(set(cols[7])),'target':cmds[key][-1]}
 save(d/'last-values.json',last);save(d/'summary.json',report)
 print(folder,report['samples'],report['imu_unique'],streams['latentos/imu'],streams['latentos/joint_state'],report['vel_axes'])
 print('imu',av(imu),'sensor states',report['states'])
 return report
folders=['.']+(['repeat'] if Path('repeat/channels.json').exists() else [])
for folder in folders:
 for name in ('decoded.jsonl.gz','imu.csv','joint_state.csv','joint_target.csv','velocity.csv','summary.json','last-values.json'):
  if (Path(folder)/name).exists():raise FileExistsError(str(Path(folder)/name))
print('total',sum(section(folder)['samples'] for folder in folders))

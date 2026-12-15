"""Recompute thresholds from archived raw MIT and feedback times; do not import estimators."""
from pathlib import Path
from collections import Counter
import csv,sys,json,hashlib,itertools
import numpy as np
root,edge,dfile,old=map(Path,sys.argv[1:])
local=Path(__file__).resolve().parent
ms=1000000
def table(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,v):
 with (local/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(v[0]));w.writeheader();w.writerows(v)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def same(x,y):
 if x=='' or x is None:assert y is None
 else:assert np.isclose(float(x),y,rtol=0,atol=1e-9),(x,y)
def estimate(t,y,cmd,c,edge,wheel):
 p=t.searchsorted(edge);idx=c.searchsorted(edge)
 first=t.searchsorted(edge-30*ms);b=y[first:p]
 med=np.median(b,axis=0)
 thresh=np.maximum([.0015,.02],6*1.4826*np.median(np.abs(b-med),axis=0))
 pos,dq,ff,kp,kd,cap=cmd.T
 tau=np.clip(ff+kp*(pos-y[p-1,0])+kd*(dq-med[1]),-cap,cap)
 change=tau[idx]-tau[idx-1]
 def outcome(status,ch='',n=None):return status,ch,(t[n]-edge)/ms if n is not None else None,max(0,t[n-1]-edge)/ms if n is not None else None,thresh[1],np.sign(change)
 if abs(change)<=1e-9:return outcome('no_effective_change')
 if any(abs(np.diff(tau[c.searchsorted(edge-30*ms)-1:idx]))>1e-9):return outcome('ambiguous_command')
 next_issue=idx+1+np.flatnonzero(np.abs(np.diff(tau[idx:]))>1e-9)[0]
 assert next_issue>idx+1
 last=t.searchsorted(c[next_issue])
 v=abs(b[:,1])>thresh[1]
 left=len(b)//2
 drift=np.median(b[left:,0])-np.median(b[:left,0])
 tm=(t[first:p]-edge)/1e9
 dt=np.median(tm[left:])-np.median(tm[:left])
 expectation=med[1]*dt
 horizon=(t[last-1]-edge)/1e9-np.median(tm)
 ongoing=abs(drift-expectation)<=.5*abs(expectation) and max(abs(med[1]),abs(drift)/dt)*horizon>=thresh[0]
 if any(v[:-1]&v[1:]) or abs(drift)>.0015 or ongoing:return outcome('preexisting_motion')
 signed=(y[p:last]-med)*np.sign(change)
 candidates=[(k,d,j) for k in range(len(signed)-2) for d in (-1,1) for j in (0,1) if min(d*signed[k:k+3,j])>=thresh[j]]
 if not candidates:return outcome('ambiguous_command')
 k,d,j=min(candidates)
 if k==0 and np.sign(change)*d*(b[-1,j]-med[j])>=thresh[j]:return outcome('preexisting_motion')
 if any(neg<0 and z<k+3 for z,neg,_ in candidates):return outcome('opposite_motion')
 return outcome('estimated',('q','dq')[j],p+k)
obs={}
for path in [dfile,*sorted(old.glob('原地*60度_*.npz'))]:
 with np.load(path) as z:
  if path==dfile: k='D';r=z['state'][:,:,:2];t=z['state_board_ns'];u=z['target'];c=z['target_board_ns'];im=z['imu_board_ns']
  else:
   k='C'+('L' if '左' in path.name else 'R')+path.stem[-1]
   r=np.stack([z['q'],z['dq']],axis=-1)
   t=z['send_ns'];u=z['raw_target'];c=z['raw_target_send_ns'];im=z['raw_imu_send_ns']
  obs[k]=(t,r,c,u,im,list(z['joint_names']))
refs={(r['turn'],r['joint']):r for r in table(edge/'起转128.csv')}
assert sha(edge/'起转128.csv')==json.loads((root/'design.json').read_text())['source']
def key(r):return (r['turn'],r['model'],r['age'])
results={(*key(r),r['joint']):r for r in table(root/'逐轴.csv')}
index=table(root/'索引.csv')
assert len(index)==len(set(map(key,index)))==96 and len(results)==1536
audit=[]
for item in index:
 g,model,age=key(item)
 t,r,c,u,im,names=obs['D' if g.startswith('D') else g]
 f=root/item['file'];assert sha(f)==item['sha256']
 z=dict(np.load(f));assert names==list(z['joint_names'])
 rel=int(z['release']);assert rel==int(item['mit_ns'])
 tx=z['mit_ns'];xx=z['mit']
 np.testing.assert_array_equal(c[c.searchsorted(tx)],tx)
 np.testing.assert_array_equal(u[c.searchsorted(tx),:,:6],xx)
 t0=t.searchsorted(rel-int(age)*ms,'right')-1
 t1=t.searchsorted(rel+75*ms)
 assert z['t_ns'][0]==int(z['first_state_ns'])==t[t0] and z['t_ns'][-1]==t[t1]
 assert int(z['first_imu_ns'])<=t[t0] and int(z['first_imu_ns']) in im
 assert min(np.diff(z['t_ns']))>0 and max(np.diff(z['t_ns']))<=500000
 st=t[t0:t1+1];real=r[t0:t1+1]
 for j,n in enumerate(names):
  raw=refs[g,n]
  row=results[g,model,age,n]
  assert int(raw['mit_ns'])==int(row['mit_ns'])==rel and raw['observable']==row['observable']
  wheel='foot' in n
  x=z['q'][:,j];v=z['dq'][:,j]
  def lerp(a):return np.interp(st-st[0],z['t_ns']-st[0],a)
  sim=np.stack([lerp(np.unwrap(x) if wheel else x),lerp(v)],1)
  origin=estimate(st,real[:,j],xx[:,j],tx,rel,wheel)
  trial=estimate(st,sim,xx[:,j],tx,rel,wheel)
  for a,p,field in [(origin,'real','actual_ms'),(trial,'sim','sim_ms')]:
   status,ch,d,lower,threshold,sign=a
   assert status==row['real' if p=='real' else 'simulated'],(g,model,age,n,a,row)
   assert ch==row[p+'_channel']
   same(row[p+'_threshold'],threshold);same(row[field],d)
  assert raw['onset_status']==origin[0] and (raw['observable']=='1')==(origin[1]=='dq')
  if raw['observable']=='1':
   same(raw['lower_ms'],origin[3]);same(raw['upper_ms'],origin[2])
   if trial[1]=='dq':
    delta=trial[2]-origin[2];lo=trial[3]-origin[2];hi=trial[2]-origin[3]
    same(row['delta'],delta);same(row['lo'],lo);same(row['hi'],hi);same(row['inside'],int(lo>=-4 and hi<=4))
    why='pair' if trial[-1]==origin[-1] else 'sign mismatch'
   else:why='position_only' if trial[1]=='q' else trial[0]
   audit.append(dict(turn=g,joint=n,model=model,age=age,why=why,delta=row['delta'],real=origin[2],
    simulated=trial[2],lo=row['lo'],hi=row['hi'],inside=row['inside'],real_sign=origin[-1],sim_sign=trial[-1]))
  if origin[1]!='dq' or trial[1]!='dq':assert not row['delta']
print('NPZ',len(index),'rows',len(results),'real',len(audit),Counter(x['why'] for x in audit))
save('matched.csv',audit)
def values(z):
 return [r for r in z if r['why']=='pair']
def code(r):return r['turn']+'-'+r['joint'][:2]
def metric(z):
 y=values(z)
 x=np.array([float(r['delta']) for r in y])
 return dict(n=len(z),paired=len(y),feasible=sum(int(r['inside']) for r in y),
            point_ok=sum(abs(x)<=4),mean_abs=np.mean(abs(x)) if len(y) else None,worst=max(abs(x)) if len(y) else None)
for r in table(root/'汇总.csv'):
 z=[x for x in audit if r['model']==x['model'] and x['age']==r['age'] and (r['cohort']=='both' or x['turn'].startswith(r['cohort']))]
 for k,val in metric(z).items():same(r[k],val)
print('36 summaries verified')
out=[]
for age in ['100','50','200']:
 data={m:[x for x in audit if x['age']==age and x['model']==m] for m in ['sr9','fit1','delay','physical']}
 ids={m:set(map(code,values(z))) for m,z in data.items()}
 common=set.intersection(*ids.values())
 shared=ids['sr9']&ids['fit1']
 print('age',age,'common',sorted(common),'pairwise',sorted(shared))
 for model,z in data.items():
  subset=[x for x in z if code(x) in common]
  count=Counter(x['why'] for x in z)
  out.append(dict(age=age,model=model,**metric(z),prior=count['preexisting_motion'],
        position=count['position_only'],overlap=count['ambiguous_command'],opposite=count['opposite_motion'],
        common=len(subset),common_ok=metric(subset)['feasible'],common_mae=metric(subset)['mean_abs']))
  print(model,'common MAE',metric(subset)['mean_abs'],[(code(r),round(float(r['delta']),4),r['inside']) for r in subset])
save('groups.csv',out)
for model in data:
 keep=set.intersection(*(set(code(x) for x in audit if x['model']==model and x['age']==age and x['why']=='pair') for age in ['50','100','200']))
 print(model,'all ages',sorted(keep))
print('primary FIT1 near boundary',[(code(x),x['delta'],x['lo'],x['hi']) for x in audit if x['model']=='fit1' and x['age']=='100' and x['delta'] and abs(float(x['delta']))>4])
paired=[]
for age in ('50','100','200'):
 for left,right in [('sr9','fit1'),('sr9','delay'),('sr9','physical'),('physical','fit1'),('delay','fit1')]:
  get=lambda m:{code(r):r for r in values(audit) if r['age']==age and r['model']==m}
  a,b=get(left),get(right)
  joint=sorted(a.keys()&b.keys())
  losses=lambda z:np.asarray([abs(float(z[k]['delta'])) for k in joint])
  gain=losses(a)-losses(b)
  use=lambda z:sum(int(z[k]['inside']) for k in joint)
  paired.append(dict(age=age,baseline=left,candidate=right,count=len(joint),common=' '.join(joint),
                     before_ok=use(a),after_ok=use(b),better=sum(gain>1e-8),worse=sum(gain< -1e-8),equal=sum(abs(gain)<=1e-8),avg_gain=np.mean(gain)))
save('contrast.csv',paired)

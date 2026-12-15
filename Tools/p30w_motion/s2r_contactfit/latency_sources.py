"""Real P30W board windows at the complete MIT gain transitions."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,gzip,json,sys,struct
import numpy as np
from s2r_transfer import sessions as raw,stand
from s2r_transfer.stand import MS,sha,write,require,dyn
import joint_response as jr
WORK=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_contactfit/latency'
SCANNED=WORK/'probe.log'
EXPECTED='a327cc8f8038b65f0ca279b5cccdffe888503b203ef36f0c4989bbaa2b6f9a4c'
SWITCHES=('B4_walk','C160_walk','C396_walk')


def table(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='')as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def events():
    require(sha(SCANNED)==EXPECTED and sha(raw.URDF)==raw.SHA,'capture list or urdf')
    old={}
    selected=[]
    for line in SCANNED.read_text().splitlines()[:-1]:
        tag,file,at,level=line.split()
        block=int(file.split('.')[0])
        src=tag[0]
        previous=old.get(tag)
        old[tag]=float(level)
        if previous is None:continue
        if len(tag)>1 and (tag,block)not in (('CT',443),('CT',1390)):continue
        if (tag,block)in [('B',1),('B',3),('C',657)]:continue
        phase={(500.,80.):'walk',(0.,500.):'rise',(80.,500.):'sit',(500.,0.):'release'}[previous,float(level)]
        selected.append((tag,block,int(at),phase,previous,float(level)))
    require(len(selected)==23,'coverage')
    return selected


def extract(job,history_ms=120):
    tag,block,at,phase,prev,level=job
    root=raw.BASE/'P30W_运动采集'/raw.SOURCES[tag[0]][0]
    if len(tag)>1:root=root/'定向遥测实录'
    fp=root/'session.json'
    session=json.loads(fp.read_text())
    if len(tag)==1:require(raw.match(tag,session) and sha(fp)==raw.SOURCES[tag][2][0],'physical identity')
    else:require(session['source_kind']=='real' and session['device']==raw.DEVICE and session['urdf_sha256']==raw.SHA,'copy source')
    fn=root/'raw'/f'{block:06}.jsonl.gz'
    records={k:[]for k in raw.LIMIT}
    name=f'{tag}{block}_{phase}'
    with gzip.open(fn)as f:
        for lineno,line in enumerate(f,1):
            if b'latentos/joint' not in line and b'latentos/imu'not in line:continue
            _,host,topic,payload=json.loads(line)
            k=raw.TOPICS.get(topic)
            if k not in records:continue
            wire=bytes.fromhex(payload)
            t,=struct.unpack_from('<q',wire,17)
            if at-history_ms*MS<=t<at+120*MS:
                records[k].append((t,host,lineno,raw.decode(k,wire)[1]))
    w=dict(joint_names=np.array(raw.NAMES),onset=np.int64(at))
    row=dict(scene=name,source=tag,block=block,at=at,kind=phase,before=prev,after=level,
             session=sha(fp),chunk=sha(fn),urdf=raw.SHA)
    for k,v in records.items():
        t,h,n,z=map(np.asarray,zip(*v))
        w[k]=z
        w[k+'_fields']=np.asarray(raw.FIELDS[k].split())
        w[k+'_send_ns'],w[k+'_mono_ns'],w[k+'_line']=t,h,n
        row[k+'_n']=len(t)
        row[k+'_board_ms']=np.diff(t).max()/MS
        row[k+'_host_ms']=np.diff(h).max()/MS
        require(not raw.gaps(k,t,h) and t[0]<at-(history_ms-10)*MS and t[-1]>at+110*MS and np.isfinite(z).all(),name+' health '+k)
    t=w['target_send_ns']
    i=t.searchsorted(at)
    u=w['target']
    require(t[i]==at and (u[i,raw.LEGS,3]==level).all()and (u[i-1,raw.LEGS,3]==prev).all(),'gain')
    require((w['state'][:,:,5]==4096).all()and not w['state'][:,:,6].any(),'state flags')
    stand.check_heart(u[:,:,6])
    stand.check_imu(w['imu_send_ns'],w['imu'])
    ix=np.flatnonzero(np.diff(u[i:,:,:6],axis=0).any((1,2)))+1+i
    row['next_ms']=(int(t[ix[0]])-at)/MS if len(ix) else None
    return name,w,row


def declarations(w):
    at=int(w['onset'])
    t=w['target_send_ns']
    i=t.searchsorted(at)
    changes=[]
    for j,n in enumerate(w['joint_names']):
        fields=np.flatnonzero(w['target'][i,j,:6]!=w['target'][i-1,j,:6])
        if len(fields):
            changes.append(dict(joint=n,field=jr.CONTROL[fields[0]],send_ns=at,mono_ns=int(w['target_mono_ns'][i])))
    return dict(changes=changes)


def analyze(w,sim=None):
    rows=jr.estimate_response(w,declarations(w),sim)['joints']
    return {q['joint']:q for q in rows}


def main(dest):
    dest.mkdir()
    with ProcessPoolExecutor(5)as p:allrows=list(p.map(extract,events()))
    wins={k:v for k,v,q in allrows}
    traces={}
    edges=[]
    for name,w,row in allrows:
        obs=analyze(w)
        row['estimated']=sum(q['real']['status']=='estimated'for q in obs.values())
        row['changed']=len(obs)
        for n in raw.NAMES:
            r=obs[n]['real'] if n in obs else {'status':'inactive'}
            edges.append(dict(scene=name,joint=n,status=r['status'],channel=r.get('channel'),
                lower_ms=(r.get('interval_ms')or[None])[0],upper_ms=r.get('delay_ms'),
                confirmed_ns=r.get('confirmation_ns'),demand_nm=r.get('command_effort_change_nm_at_baseline')))
        traces.update({name+'_'+k:v for k,v in w.items()})
        print(name,len(obs),row['estimated'],row['next_ms'])
    for left,right in [('C160_walk','CT443_walk'),('C396_walk','CT1390_walk')]:
        for key in ('state','imu','target'):
            for suffix in ('','_send_ns'):np.testing.assert_array_equal(wins[left][key+suffix],wins[right][key+suffix])
    for job in events():
        if job[:2] not in [('C',160),('C',396)]:continue
        name,w,row=extract(job,2200)
        for k in raw.LIMIT:
            count=len(wins[name][k])
            for suffix in ('','_send_ns','_mono_ns','_line'):
                np.testing.assert_array_equal(wins[name][k+suffix],w[k+suffix][-count:])
        pre=w['target'][w['target_send_ns']<w['onset'],:,:6]
        require((pre==pre[:1]).all(),'active preview')
        traces.update({name+'_'+k:v for k,v in w.items()})
        row['scene']=name+'_control'
        row.update(estimated=None,changed=None)
        allrows.append((name,w,row))
    with (dest/'实测.npz').open('xb')as f:np.savez_compressed(f,**traces)
    table(dest/'来源.csv',[q for _,_,q in allrows])
    table(dest/'实机边沿.csv',edges)


if __name__=='__main__':main(Path(sys.argv[1]))

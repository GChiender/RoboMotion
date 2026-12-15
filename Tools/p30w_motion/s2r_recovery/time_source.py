"""Cross-check archived native samples directly against read-only wire bytes."""
import sys,json,gzip,struct
from pathlib import Path
import numpy as np
from .time_replay import events,e,need,C

TOPIC={'latentos/imu':'imu','latentos/joint_state':'state','latentos/joint_command_mit':'target'}
HEAD={'imu':'15379a1b38d27f0a','target':'93b3dfe88601d6aa','state':'3aad1cc3561cce04'}
NAMES=b''.join(struct.pack('<I',len(k))+k.encode() for k in e.AXES)

def unpack(tag,data):
    need(data[:17]==bytes.fromhex('4c4f434401000000'+HEAD[tag]+'01'),'unexpected schema')
    board,=struct.unpack_from('<q',data,17)
    if tag=='imu':
        parts=[]
        start=25
        for n in (3,3,4):
            schema,stamp,*v=struct.unpack_from('<Bq'+str(n)+'d',data,start)
            need(schema==1 and stamp==board,'IMU sub-clock differs')
            parts.extend(v)
            start+=9+8*n
        need(len(data)==start,'extra bytes')
        return board,np.array(parts)
    need(data[25]==16 and data[26:298]==NAMES,'axes order')
    fmt='<48d80h' if tag=='state' else '<96d16h'
    return board,np.array(struct.unpack(fmt,data[298:])).reshape(-1,16).T

def check(k,r,files):
    ix={tag:0 for tag in HEAD}
    out=[]
    for f,h in files:
        need(e.sha(f)==h,'raw digest')
        counts={tag:0 for tag in HEAD}
        for row in gzip.open(f,'rb'):
            _,mono,topic,wire=json.loads(row)
            if topic not in TOPIC:continue
            tag=TOPIC[topic]
            host=r[tag+'_host_mono_ns']
            if not host[0]<=mono<=host[-1]:continue
            board,value=unpack(tag,bytes.fromhex(wire))
            i=ix[tag]
            need(r[tag+'_board_ns'][i]==board and mono==host[i],'clock mismatch')
            need(np.array_equal(r[tag][i],value),'value mismatch '+tag)
            counts[tag]+=1
            ix[tag]+=1
        out.append(dict(group=k,file=str(f),sha256=h,**counts))
    for tag in HEAD:need(ix[tag]==len(r[tag]),'incomplete native source')
    print(k,ix)
    return out

def run(main,old,out):
    rows=[]
    for k,r,_,_,path in events(main,old):
        if k=='small':
            sums=(main.parent/'原始文件.sha256').read_text().splitlines()
            base=main.parents[2]/'P30W_运动采集'/main.parent.name
            tab={Path(line.split('  ')[1]):line.split('  ')[0]for line in sums}
            files=[Path('定向遥测实录/raw')/('%06d.jsonl.gz'%v)for v in range(60,73)]
            rows.extend(check('D',r,[(base/f,tab[f])for f in files]))
        elif k in C:
            checks=json.loads(path.with_suffix('.json').read_text())['sha256']
            rows.extend(check(k,r,sorted((Path(p),v)for p,v in checks.items()if '/定向遥测实录/raw/' in p)))
    e.table(out/'原包.csv',rows)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))

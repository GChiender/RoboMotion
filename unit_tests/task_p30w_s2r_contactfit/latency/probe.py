from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip,struct,binascii,sys
from s2r_transfer import sessions as s
def scan(job):
 tag,p=job
 data=gzip.decompress(p.read_bytes())
 match=b',"latentos/joint_command_mit","'
 out=[];k=0;old=None;last=None;n=0
 while True:
  k=data.find(match,k)
  if k<0:break
  k+=len(match); u=k+2*(298+48*8)
  if old!=data[u:u+16]:
   old=data[u:u+16]
   t=struct.unpack('<q',binascii.unhexlify(data[k+34:k+50]))[0]
   v=struct.unpack('<d',binascii.unhexlify(old))[0]
   out.append((t,v))
  n+=1
 return tag,p.stem,n,out

if __name__=='__main__':
 a=s.BASE/'P30W_运动采集'
 dirs={key:a/v[0]for key,v in s.SOURCES.items()}
 dirs.update({tag:dirs[tag[0]]/'定向遥测实录'for tag in ('CT','DT')})
 names=[(k,p)for k,d in dirs.items()for p in sorted((d/'raw').glob('*.jsonl.gz'))]
 old=None;hits=0
 with ProcessPoolExecutor(5) as pool:
  for t,p,n,out in pool.map(scan,names):
   hits+=n
   for x,y in out:
    if old!=(t,y):print(t,p,x,y,flush=True)
    old=(t,y)
 print(len(names),hits)

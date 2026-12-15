"""Record native MJPEG in the verified dual-camera mode, addressed by physical USB port."""
import fcntl, json, mmap, os, select, struct, sys, time
from pathlib import Path

node, expected_port = sys.argv[1:3]
assert node in ('video0','video2')
matches=[p for p in Path('/sys/class/video4linux').glob('video[0-9]*') if expected_port in str((p/'device').resolve()) and (p/'index').read_text().strip()=='0']
if len(matches)!=1: raise RuntimeError('expected exactly one capture endpoint at '+expected_port)
node=matches[0].name
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
assert os.uname().nodename=='P30W-C0-HW0D3'
fd=os.open('/dev/'+node,os.O_RDWR|os.O_NONBLOCK)
def ioctl(number, size, initial=()):
    data=bytearray(size)
    for offset,value in initial: struct.pack_into('=I',data,offset,value)
    fcntl.ioctl(fd,number,data,True)
    return data
def uint(data,offset):return struct.unpack_from('=I',data,offset)[0]
def send(meta,payload):
    h=json.dumps(meta,separators=(',',':')).encode()
    out=sys.stdout.buffer
    out.write(struct.pack('>II',len(h),len(payload)));out.write(h);out.write(payload);out.flush()
f=bytearray(208);struct.pack_into('=I',f,0,1);struct.pack_into('=II4sI',f,8,1280,720,b'MJPG',0)
fcntl.ioctl(fd,0xc0d05605,f,True)
p=ioctl(0xc0cc5615,204,[(0,1)])
struct.pack_into('=II',p,12,1,10)
fcntl.ioctl(fd,0xc0cc5616,p,True)
fmt=ioctl(0xc0d05604,208,[(0,1)])
width,height,pixel=struct.unpack_from('=II4s',fmt,8)
if pixel!=b'MJPG': raise RuntimeError('camera is not in native MJPG mode')
p=ioctl(0xc0cc5615,204,[(0,1)])
num,den=struct.unpack_from('=II',p,12)
send(dict(type='format',width=width,height=height,fourcc=pixel.decode(),fps_num=den,fps_den=num,
          boot_id=boot,node=node,sysfs=str(Path('/sys/class/video4linux',node,'device').resolve())),b'')
req=ioctl(0xc0145608,20,[(0,8),(4,1),(8,1)])
buffers=[]
for i in range(uint(req,0)):
    init=[(0,i),(4,1),(60,1)]
    b=ioctl(0xc0585609,88,init)
    buffers.append(mmap.mmap(fd,uint(b,72),flags=mmap.MAP_SHARED,prot=mmap.PROT_READ|mmap.PROT_WRITE,offset=uint(b,64)))
    ioctl(0xc058560f,88,init)
ioctl(0x40045612,4,[(0,1)])
while True:
    if not select.select([fd],[],[],4)[0]:raise RuntimeError('device frame timeout')
    try:b=ioctl(0xc0585611,88,[(4,1),(60,1)])
    except BlockingIOError:continue
    i,used,flags=uint(b,0),uint(b,8),uint(b,12)
    seconds,usecs=struct.unpack_from('=qq',b,24)
    stamp=seconds*10**9+usecs*1000
    before=time.monotonic_ns();wall=time.time_ns();after=time.monotonic_ns()
    off=wall-(before+after)//2
    if i>=len(buffers) or used>len(buffers[i]):raise RuntimeError('invalid v4l2 buffer size')
    frame=buffers[i][:used]
    ioctl(0xc058560f,88,[(0,i),(4,1),(60,1)])
    mono_ok=flags&0xe000==0x2000 and stamp>0 and -1_000_000<=after-stamp<=5_000_000_000
    send(dict(type='frame',sequence=uint(b,56),v4l2_flags=flags,v4l2_mono_ns=stamp,
              board_unix_ns=stamp+off if mono_ok else None,boot_id=boot,clock_offset_ns=off,
              clock_uncertainty_ns=(after-before+1)//2,board_dequeue_mono_ns=after),frame)

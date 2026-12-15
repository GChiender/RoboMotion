import os,fcntl,mmap,struct,time,select,hashlib,sys,json
def call(fd,code,b):
 fcntl.ioctl(fd,code,b,True)
 return b
def grab(p):
 fd=os.open(p,os.O_RDWR|os.O_NONBLOCK)
 buffers=[]
 try:
  fmt=bytearray(208);struct.pack_into('=I',fmt,0,1)
  call(fd,0xc0d05604,fmt)
  w,h,fmtid=struct.unpack_from('=II4s',fmt,8)
  print(p,w,h,fmtid,flush=True)
  req=bytearray(struct.pack('=5I',3,1,1,0,0))
  call(fd,0xc0145608,req)
  for i in range(struct.unpack_from('=I',req)[0]):
   b=bytearray(88)
   struct.pack_into('=II',b,0,i,1);struct.pack_into('=I',b,60,1)
   call(fd,0xc0585609,b)
   off,size=struct.unpack_from('=I',b,64)[0],struct.unpack_from('=I',b,72)[0]
   buffers.append(mmap.mmap(fd,size,mmap.MAP_SHARED,mmap.PROT_READ|mmap.PROT_WRITE,offset=off))
   call(fd,0xc058560f,b)
  st=bytearray(struct.pack('=I',1));call(fd,0x40045612,st)
  try:
   for i in range(4):
    if not select.select([fd],[],[],2)[0]:raise TimeoutError('no image in 2s')
    b=bytearray(88);struct.pack_into('=I',b,4,1);struct.pack_into('=I',b,60,1)
    call(fd,0xc0585611,b)
    index,typ,n,flags=struct.unpack_from('=IIII',b);seq=struct.unpack_from('=I',b,56)[0]
    payload=buffers[index][:n]
    print('frame',p,seq,n,'error',bool(flags&64),'sha256',hashlib.sha256(payload).hexdigest(),'first2',payload[:2].hex(),flush=True)
    call(fd,0xc058560f,b)
  finally:call(fd,0x40045613,st)
 finally:
  for buf in buffers:buf.close()
  os.close(fd)
for path in sys.argv[1:]:
 try:grab(path)
 except Exception as exc:print(path,repr(exc))

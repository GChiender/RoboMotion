import os,struct,fcntl,glob,json,errno
def query(fd,n,size,*words):
 b=bytearray(size)
 if words: struct.pack_into('='+len(words)*'I',b,0,*words)
 req=((3 if n else 2)<<30)|(size<<16)|(86<<8)|n
 fcntl.ioctl(fd,req,b,True)
 return b
def enum(fd,n,size,*args):
 for i in range(128):
  try: yield query(fd,n,size,i,*args)
  except OSError as e:
   if e.errno==errno.EINVAL:return
   raise
def word(b,offset=0):return struct.unpack_from('=I',b,offset)[0]
def string(b):return bytes(b).split(b'\0')[0].decode(errors='replace')
for p in sorted(glob.glob('/dev/video[0-9]*'))[:12]:
 try:
  fd=os.open(p,os.O_RDWR|os.O_NONBLOCK)
 except OSError as e:
  print(p,str(e));continue
 try:
  a=query(fd,0,104);cap=word(a,88) if word(a,84)&(1<<31) else word(a,84)
  print(p,string(a[:16]),string(a[16:48]),string(a[48:80]),hex(cap),'capture',bool(cap&1),'metadata',bool(cap&0x800000))
  if not cap&1:continue
  for f in enum(fd,2,64,1):
   code=word(f,44);print('format',string(f[44:48]),string(f[12:44]))
   for size in enum(fd,74,44,code):
    if word(size,8)!=1: print('range',list(struct.unpack_from('=6I',size,12)));continue
    w,h=struct.unpack_from('=II',size,12)
    rates=[]
    for i in enum(fd,75,52,code,w,h):
     if word(i,16)==1:rates.append(round(word(i,24)/max(1,word(i,20)),3))
    print(w,h,rates)
 except OSError as e:print(p,str(e))
 finally:os.close(fd)

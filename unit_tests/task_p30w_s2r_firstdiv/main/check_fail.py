from s2r_firstdiv.infer import *
r,_=prev.lateral()
failed=[z for z in read(HERE/'共时/逐拍.csv') if z['exact']=='0' and z['clock']=='nominal']
for f in failed:
 t=int(f['sim'])
 print(f['n'],*((k,np.round((t-r[k][r[k].searchsorted(t)-3:r[k].searchsorted(t)+1])/MS,3)) for k in ['send_ns','raw_imu_send_ns','cmd_t']))

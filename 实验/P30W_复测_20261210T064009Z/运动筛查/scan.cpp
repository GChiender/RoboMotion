#include <cstdio>
#include <cstring>
#include <cmath>
#include <charconv>
#include <algorithm>
using namespace std;
template<class T> bool parse(const char*&p, T&x){auto r=from_chars(p,p+64,x);p=r.ptr+1;return r.ec==errc{};}
double file_min[16],file_max[16],leg_range, wheel_range;
struct bin {
 long long t=0,e=0,dt=0; int n=0,nerr=0,nstate=0,l=0,w=0,l2=0,w2=0,broken=0;
 double lpk=0,wpk=0,lm[16]={},lx[16]={},dr=0,wr=0;
 void print(int j,int k){
 if(n)printf("%d\t%d\t%lld\t%lld\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.9g\t%.9g\t%.9g\t%.9g\t%lld\t%d\t%.9g\t%.9g\n",j,k,t,e,n,nerr,nstate,l,w,l2,w2,lpk,wpk,dr,wr,dt,broken,leg_range,wheel_range);}
};
int main(){
 char line[16384]; int j=-1,k=0; bin b; long long prev=0;
 while(fgets(line,sizeof line,stdin)){
 if(line[0]=='#'){b.print(j,k);b={};j++;k=0;prev=0;leg_range=wheel_range=0;continue;}
 const char *p=strstr(line,"data.send_time_ns="); if(!p){fprintf(stderr,"bad line %d %d\n",j,k);return 2;} p+=18;long long t;if(!parse(p,t))return 3;
 if(b.n==50){b.print(j,k);k+=b.n;b={};}
 if(!b.n)b.t=t;
 b.n++;b.e=t;if(prev){b.dt=max(b.dt,t-prev);b.broken+=t<=prev || t-prev>4000000LL;}prev=t;
 if(!strstr(p,R"xx(data.joint_num=16 data.joint_name=["FL_hip_joint","FL_thigh_joint","FL_calf_joint","FL_foot_joint","RL_hip_joint","RL_thigh_joint","RL_calf_joint","RL_foot_joint","FR_hip_joint","FR_thigh_joint","FR_calf_joint","FR_foot_joint","RR_hip_joint","RR_thigh_joint","RR_calf_joint","RR_foot_joint"])xx"))return 7;
 const char *q=strstr(p,"data.position=[");if(!q)return 3;q+=15;
 double pos[16],v;int nl=0,nw=0;for(auto &a:pos)if(!parse(q,a)||!isfinite(a))return 4;
 q=strstr(q,"data.velocity=[");if(!q)return 5;q+=15;
 for(int i=0;i<16;i++){
 if(!parse(q,v)||!isfinite(v))return 6;
 if(b.n==1) b.lm[i]=b.lx[i]=pos[i];
 b.lm[i]=min(b.lm[i],pos[i]);b.lx[i]=max(b.lx[i],pos[i]);
 bool wheel=(i%4)==3;
 if(k==0 && b.n==1)file_min[i]=file_max[i]=pos[i];
 file_min[i]=min(file_min[i],pos[i]);file_max[i]=max(file_max[i],pos[i]);
 auto &fr=wheel?wheel_range:leg_range;fr=max(fr,file_max[i]-file_min[i]);
 auto &r=wheel?b.wr:b.dr;r=max(r,b.lx[i]-b.lm[i]);
 auto &peak=wheel?b.wpk:b.lpk;peak=max(peak,abs(v));
 if(wheel)nw+=abs(v)>.1;else nl+=abs(v)>.05;
 }
 b.l+=nl>0;b.w+=nw>0;b.l2+=nl>=2;b.w2+=nw>=2;
 if(!strstr(q,"data.err_num=[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]"))b.nerr++;
 if(!strstr(q,"data.state_num=[4096,4096,4096,4096,4096,4096,4096,4096,4096,4096,4096,4096,4096,4096,4096,4096]"))b.nstate++;
 }
 b.print(j,k);return ferror(stdin);
}

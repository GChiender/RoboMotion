// CPU ray casting in the graded floor frame, with finite-height cabinet occlusion.
#include <cmath>
#include <algorithm>
using namespace std;
static double frac(double x){return x-floor(x);}
static double inv(double x){return abs(x)>1e-10?1./x:copysign(1e10,x);}
struct Color {int r,g,b;};
extern "C" void camera(const double *q,int cam,const double *map,int n,const double *point,
                        unsigned char *out,double fl,double k,double mount,double power){
    double a=q[3],b=q[4],c=q[5],d=q[6],s=cam?-1.:1.;
    // Basis vectors on the imager, rotated from body to world coordinates.
    double F[]={s*(1-2*(c*c+d*d)),s*2*(b*c+a*d),s*2*(b*d-a*c)};
    double R[]={s*2*(a*d-b*c),-s*(1-2*(b*b+d*d)),-s*2*(c*d+a*b)};
    double D[]={-2*(b*d+a*c),-2*(c*d-a*b),2*(b*b+c*c)-1};
    const double grade=tan(2.25*3.141592653589793/180.);
    double X=q[0]+mount*F[0]-.12*D[0],Y=q[1]+mount*F[1]-.12*D[1];
    double Z=q[2]+mount*F[2]-.12*D[2]-(map[0]-X)*grade;
    const Color surfaces[]={{53,120,147},{128,152,161},{62,144,132},{153,122,75},{87,106,135}};
    for(int v=0;v<54;v++)for(int u=0;u<96;u++){
        double i=(u-47.5)/fl,j=(v-26.5)/fl,l=1+k*(i*i+j*j);
        double dx=F[0]*l+R[0]*i+D[0]*j,dy=F[1]*l+R[1]*i+D[1]*j;
        double dz=F[2]*l+R[2]*i+D[2]*j+grade*dx;
        double fx=inv(dx),fy=inv(dy),fz=inv(dz);
        double ex=((dx>0?map[0]:0)-X)*fx,ey=((dy>0?map[1]:0)-Y)*fy;
        double ez=((dz>0?3.6:0)-Z)*fz;
        double t=min({ex,ey,ez});
        int id=ez<=t?(dz>0?-2:-3):-1,face=ex<ey?0:1;
        for(int h=0;h<n;h++){
            const double *w=map+2+5*h;
            double a1=(w[0]-X)*fx,a2=(w[2]-X)*fx;
            double b1=(w[1]-Y)*fy,b2=(w[3]-Y)*fy;
            double lo=max(min(a1,a2),min(b1,b2)),hi=min(max(a1,a2),max(b1,b2));
            if(lo>=t || hi<lo || hi<.01)continue;
            double z1=-Z*fz,z2=(w[4]-Z)*fz,enter=max(lo,min(z1,z2));
            if(enter>.01 && enter<t && enter<=min(hi,max(z1,z2))){
                t=enter;id=h;
                face=enter>lo?2:int(min(a1,a2)<min(b1,b2));
            }
        }
        if(point){
            double x=X-point[0],y=Y-point[1],A=dx*dx+dy*dy,B=x*dx+y*dy;
            double det=B*B-A*(x*x+y*y-.14*.14);
            if(A>1e-10 && det>0){
                double rt=sqrt(det),lo=(-B-rt)/A,hi=(-B+rt)/A;
                double bottom=(.32-Z)*fz,top=(.78-Z)*fz;
                double at=max({lo,min(bottom,top),.025});
                if(at<t && at<=min(hi,max(bottom,top))){id=-4;t=at;}
            }
        }
        double x=X+t*dx,y=Y+t*dy,z=Z+t*dz;
        double along=face==0?y:x;
        Color color; int light=0;
        if(id==-4){color={215,49,31};}
        else if(id==-3){
            color={(int(floor(x)+floor(y))%2?84:92),106,116};
            if(frac(x)<.022||frac(y)<.022)color={60,72,80};
            if((frac(x*.25)<.022||frac(y*.25)<.022)&&frac((x+y)*1.25)<.76)color={211,173,82};
        }else if(id==-2){
            color={193,206,209};
            if(frac(x*.4)<.08&&frac(y*.3)<.65)color={234,245,248};
            if(frac(y)<.04)color={143,165,175};
        }else if(id==-1){
            color=z<.52?Color{65,96,120}:Color{175,192,201};
            if(z>.52&&z<.67)color={57,144,150};
            if(z>1.35&&z<2.27&&frac(along*.35)<.7)color={103,152,182};
            if(frac(along*.7)<.045)color={71,89,107};
        }else{
            color=surfaces[id%5];
            if(face==2)color={156,184,195};
            else if(frac(along*1.45)<.06 || z<.10)color={54,68,83};
            else if(z>.64&&z<.72)color={232,180,81};
            else if(z>.91&&z<1.16&&frac(along*1.45)<.51)color={210,226,218};
            else if(z>.16&&z<.42&&frac(z*20)<.44)color={52,76,88};
            else light=int(min(50.,42*z)-23);
        }
        // A fixed 3 m grid of downward sources 0.30 m below the ceiling.
        // Sum the four neighbouring broad beams with softened inverse square falloff.
        // Ambient fill is constant. No synthetic shot noise or automatic exposure.
        double gain=1.;
        if(power>0.){
            double ux=3.*frac((x-1.5)/3.),uy=3.*frac((y-1.5)/3.);
            double height=max(0.,3.30-z),irr=0.;
            for(double lx:{ux,ux-3.})for(double ly:{uy,uy-3.}){
                double r2=lx*lx+ly*ly+height*height+.25;
                irr+=height/(r2*sqrt(r2));
            }
            // Camera response with a smooth shoulder and radial lens falloff.
            double radius=i*i+j*j;
            double field=1./(1.+.12*radius);
            gain=sqrt(.53+power*irr/(.64+irr))*field;
        }
        out[0]=clamp(int((color.r+light)*gain+.5),0,255);
        out[1]=clamp(int((color.g+light)*gain+.5),0,255);
        out[2]=clamp(int((color.b+light)*gain+.5),0,255);
        out+=3;
    }
}

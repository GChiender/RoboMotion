"""Fuse four bilinear samples and the ordered 16-element reduction on GPU."""
import ctypes as C
from functools import lru_cache
from unittest.mock import patch
import torch
from s2r_contact import rgb_kernel as compile_op

SOURCE=r"""
__device__ __forceinline__ float interpol(const float *a, float2 v, int h, int w) {
    float fx=__fmaf_rn(v.x+1.f,(float)w,-1.f)*.5f;
    float fy=__fmaf_rn(v.y+1.f,(float)h,-1.f)*.5f;
    if(!(fx>=-1.f && fx<w && fy>=-1.f && fy<h)) return 0.f;
    int x=__float2int_rd(fx), y=__float2int_rd(fy);
    float u=(x+1)-fx, l=fx-x, t=(y+1)-fy, b=fy-y;
    float sum=0.f;
    if(x>=0 && y>=0) sum=__fmaf_rn(a[(w*y+x)*32],u*t,sum);
    if(x<w-1 && y>=0) sum=__fmaf_rn(a[(w*y+x+1)*32],l*t,sum);
    if(x>=0 && y<h-1) sum=__fmaf_rn(a[(w*y+x+w)*32],u*b,sum);
    if(x<w-1 && y<h-1) sum=__fmaf_rn(a[(w*y+x+w+1)*32],l*b,sum);
    return sum;
}
__device__ __forceinline__ float dot(const float *x,const float2 *g,const float *weight,
                                    int p, int n, int c,int h,int w) {
    const float *a=x+((n*h*w)*32+c);
    float v[4];
    #pragma unroll
    for(int j=0;j<4;j++) v[j]=interpol(a,g[4*p+j],h,w)*weight[j];
    return (v[0]+v[1])+(v[2]+v[3]);
}
extern "C" __global__ void pool(const float *a,const float *b,const float *c,const float *d,
    const float2 *ga,const float2 *gb,const float2 *gc,const float2 *gd,
    const float *wp,float *out, int q, int h, int w){
    int i=blockIdx.x*blockDim.y+threadIdx.y;
    if(i>=q)return;
    int n=blockIdx.y, ch=threadIdx.x, p=n*q+i;
    const float *s=wp+16*p;
    float t0=dot(a,ga,s,p,n,ch,h,w);
    float t1=dot(b,gb,s+4,p,n,ch,h/2,w/2);
    float t2=dot(c,gc,s+8,p,n,ch,h/4,w/4);
    float t3=dot(d,gd,s+12,p,n,ch,h/8,w/8);
    out[32*p+ch]=(t0+t1)+(t2+t3);
}
"""

@lru_cache(maxsize=1)
def build():
    # Reuse the previous NVRTC loader, including --fmad=false. Initialization is serial.
    with patch.object(compile_op,'CUDA',SOURCE):
        return compile_op.Fuse()


def grid(x,g,weights):
    n,_,q,_=weights.shape
    op=build()
    if (len(x)!=4 or len(g)!=4 or not 0<n<=32 or not 0<q<=4096 or
            weights.shape!=(n,1,q,16) or weights.device.index!=op.dev
            or op.dev!=torch.cuda.current_device()):
        raise ValueError('invalid graph')
    h,w=x[0].shape[-2:]
    if (h,w) not in ((40,72),(56,48)):
        raise ValueError('unknown geometry')
    tensors=[t.permute(0,2,3,1).contiguous() for t in x]+list(g)+[weights]
    for j,t in enumerate(tensors):
        if not (t.device==weights.device and t.is_cuda and t.dtype==torch.float32
                and t.is_contiguous() and t.data_ptr()%8==0):
            raise ValueError('device or layout')
        if j<4 and t.shape!=(n,h>>j,w>>j,32) or 4<=j<8 and t.shape!=(n,q,4,2):
            raise ValueError('bad dimensions')
    out=weights.new_empty((n,q,32))
    pars=[C.c_void_p(t.data_ptr()) for t in [*tensors,out]]+[C.c_int(i) for i in (q,h,w)]
    argv=(C.c_void_p*len(pars))(*[C.addressof(t) for t in pars])
    stream=C.c_void_p(torch.cuda.current_stream().cuda_stream)
    compile_op.call(op.lib.cuLaunchKernel,op.fun,(q+7)//8,n,1,32,8,1,0,stream,argv,None)
    return out.transpose(1,2).contiguous()

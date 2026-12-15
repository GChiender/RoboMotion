"""A fixed, in-memory CUDA reduction for the four levels of Grounding DINO.
No files, external compilation, model weights, or thresholds are modified.
"""
import ctypes as C
from pathlib import Path
from s2r_rgb.inputs import require

CUDA=r'''
__device__ __forceinline__ float dot4_ordered(float4 x, float4 w) {
    float a=__fadd_rn(__fmul_rn(x.x,w.x), __fmul_rn(x.y,w.y));
    float b=__fadd_rn(__fmul_rn(x.z,w.z), __fmul_rn(x.w,w.w));
    return __fadd_rn(a,b);
}
extern "C" __global__ void pool(const float4 *a,const float4 *b,
    const float4 *c,const float4 *d,const float4 *w,float *out, int q) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=q)return;
    int p=(blockIdx.y*32+blockIdx.z)*q+i;
    int j=(blockIdx.y*q+i)*4;
    float lo=__fadd_rn(dot4_ordered(a[p],w[j]),dot4_ordered(b[p],w[j+1]));
    float hi=__fadd_rn(dot4_ordered(c[p],w[j+2]),dot4_ordered(d[p],w[j+3]));
    out[p]=__fadd_rn(lo,hi);
}
'''

def reduced(levels,w):
    import torch
    require(len(levels)==4 and levels[0].ndim==4,'levels')
    n,h,q,k=levels[0].shape
    require(0<n<=32 and h==32 and 0<q<=4096 and k==4 and w.shape==(n,1,q,16),'axes')
    for v in [*levels,w]:
        require(v.is_cuda and v.device==w.device and v.dtype==torch.float32
                and v.is_contiguous() and v.data_ptr()%16==0,'device or stride')
    require(w.device.index==torch.cuda.current_device() and all(x.shape==(n,h,q,k) for x in levels),'layout')
    return n,h,q


def call(f,*args):
    rc=f(*args)
    if rc:raise RuntimeError(f'{f.__name__} failed code {rc}')


class Fuse:
    def __init__(self):
        import torch,nvidia.cuda_nvrtc
        torch.cuda.init()
        self.dev=torch.cuda.current_device()
        torch.empty(1,device="cuda")  # Initialize the active PyTorch primary context.
        major,minor=torch.cuda.get_device_capability()
        p=Path(nvidia.cuda_nvrtc.__file__).parent/'lib/libnvrtc.so.12'
        nv=C.CDLL(str(p))
        cu=self.lib=C.CDLL('libcuda.so.1')
        program=C.c_void_p()
        call(nv.nvrtcCreateProgram,C.byref(program),CUDA.encode(),b'pool.cu',0,None,None)
        try:
            opts=(C.c_char_p*2)(f'--gpu-architecture=sm_{major}{minor}'.encode(),b'--fmad=false')
            call(nv.nvrtcCompileProgram,program,2,opts)
            size=C.c_size_t()
            call(nv.nvrtcGetCUBINSize,program,C.byref(size))
            data=C.create_string_buffer(size.value)
            call(nv.nvrtcGetCUBIN,program,data)
        finally:
            call(nv.nvrtcDestroyProgram,C.byref(program))
        self.mod=C.c_void_p()
        self.fun=C.c_void_p()
        call(cu.cuModuleLoadData,C.byref(self.mod),data)
        call(cu.cuModuleGetFunction,C.byref(self.fun),self.mod,b'pool')

    def __call__(self,a,b,c,d,w):
        import torch
        n,h,q=reduced((a,b,c,d),w)
        require(w.device.index==self.dev,'GPU context')
        out=w.new_empty((n,h,q))
        params=[C.c_void_p(v.data_ptr()) for v in (a,b,c,d,w,out)]+[C.c_int(q)]
        argv=(C.c_void_p*len(params))(*[C.addressof(x) for x in params])
        stream=C.c_void_p(torch.cuda.current_stream().cuda_stream)
        call(self.lib.cuLaunchKernel,self.fun,(q+127)//128,n,h,128,1,1,0,stream,argv,None)
        return out

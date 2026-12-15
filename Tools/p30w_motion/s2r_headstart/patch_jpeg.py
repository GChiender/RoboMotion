"""JPEG-domain same-source feasibility. Only for explicitly available 8-bit packets."""
from functools import lru_cache
from tempfile import TemporaryDirectory
from io import BytesIO
from pathlib import Path
import ctypes as ct
import subprocess
import numpy as np
from PIL import Image

C=r'''
#include <stdio.h>
#include <stdint.h>
#include <setjmp.h>
#include <jpeglib.h>
struct guarded_error { struct jpeg_error_mgr base; jmp_buf fail; };
static void failure(j_common_ptr j) {
    struct guarded_error *e=(struct guarded_error *)j->err;
    longjmp(e->fail,1);
}
int inspect_coeff(const unsigned char *bytes, unsigned long n, int32_t *layout,
        int32_t *quant, int32_t *lo, int32_t *hi, int capacity){
    struct jpeg_decompress_struct j={0};
    struct guarded_error err;
    j.err=jpeg_std_error(&err.base);
    err.base.error_exit=failure;
    if(setjmp(err.fail)){ jpeg_destroy_decompress(&j);return -1; }
    jpeg_create_decompress(&j);
    jpeg_mem_src(&j,bytes,n);
    if(jpeg_read_header(&j,TRUE)!=JPEG_HEADER_OK || j.num_components!=3 ||
       j.image_width>1280 || j.image_height>720 || j.data_precision!=8 ||
       j.jpeg_color_space!=JCS_YCbCr){ jpeg_destroy_decompress(&j);return -2; }
    layout[0]=j.image_width;layout[1]=j.image_height;
    jvirt_barray_ptr *p=jpeg_read_coefficients(&j);
    if(!p){jpeg_destroy_decompress(&j);return -3;}
    int count=0;
    for(int c=0;c<3;c++){
        jpeg_component_info *comp=&j.comp_info[c];
        if(!comp->quant_table){jpeg_destroy_decompress(&j);return -4;}
        layout[2+4*c]=comp->h_samp_factor;layout[3+4*c]=comp->v_samp_factor;
        layout[4+4*c]=comp->width_in_blocks;layout[5+4*c]=comp->height_in_blocks;
        for(int k=0;k<64;k++)quant[64*c+k]=comp->quant_table->quantval[k];
        for(JDIMENSION row=0;row<comp->height_in_blocks;row++){
            JBLOCKARRAY blocks=(*j.mem->access_virt_barray)((j_common_ptr)&j,p[c],row,1,FALSE);
            for(JDIMENSION x=0;x<comp->width_in_blocks;x++){
                if(capacity-count<64){jpeg_destroy_decompress(&j);return -5;}
                for(int k=0;k<64;k++){
                    int q=quant[64*c+k],a=blocks[0][x][k];
                    if(q<1 || q>255){jpeg_destroy_decompress(&j);return -6;}
                    lo[count]=(2*a-1)*q;
                    hi[count]=(2*a+1)*q;
                    count++;
                }
            }
        }
    }
    int ok=jpeg_finish_decompress(&j) && err.base.num_warnings==0;
    jpeg_destroy_decompress(&j);
    return ok?count:-7;
}
'''

@lru_cache(None)
def access():
    with TemporaryDirectory(prefix='jpeg-diagnostic-') as folder:
        path=Path(folder)/'coeff.so'
        subprocess.run(['cc','-std=c11','-O2','-fPIC','-shared','-x','c','-','-o',str(path),'-ljpeg'],
                       input=C.encode(),check=True)
        f=ct.CDLL(str(path)).inspect_coeff
        f.argtypes=[ct.c_char_p,ct.c_ulong]+[ct.c_void_p]*4+[ct.c_int]
        f.restype=ct.c_int
        return f

def packet(x,q):
    stream=BytesIO()
    Image.fromarray(x).save(stream,'JPEG',quality=int(q))
    return stream.getvalue()

def decode(b):
    with Image.open(BytesIO(b)) as im:return np.array(im.convert('RGB'))

def signature(b):
    if type(b)!=bytes or b[:2]!=b'\xff\xd8' or b[-2:]!=b'\xff\xd9':raise ValueError('incomplete JPEG')
    with Image.open(BytesIO(b)) as im:
        w,h=im.size
    if w>1280 or h>720:raise ValueError('unsupported dimensions')
    layout=np.empty(14,np.int32)
    quant=np.empty(192,np.int32)
    low=np.empty(((w+7)//8)*((h+7)//8)*64*3,np.int32)
    high=np.empty_like(low)
    n=access()(b,len(b),layout.ctypes.data,quant.ctypes.data,low.ctypes.data,high.ctypes.data,len(low))
    if n<=0:raise ValueError('unsupported JPEG data')
    return (layout.tobytes(),quant.tobytes(),low[:n],high[:n])

def compatibility(data):
    if len(data)!=4 or len({x[0] for x in data})!=1:
        raise ValueError('four packets with matching layout required')
    varied=len({x[1] for x in data})>1
    lo=data[0][2].copy()
    hi=data[0][3].copy()
    for _,_,a,b in data[1:]:
        np.maximum(lo,a,out=lo)
        np.minimum(hi,b,out=hi)
    bad=int(np.count_nonzero(lo>hi))
    return varied and bad==0,bad

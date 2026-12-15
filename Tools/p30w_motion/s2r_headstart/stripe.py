"""Native OpenCV area resampling of the fixed P30W RGB input. Caller owns the dedicated pool."""
import cv2
import numpy as np

def resize(x,n,pool):
    if x.dtype!=np.uint8 or x.shape!=(720,1280,3) or n not in (1,2,4):
        raise ValueError('unsupported RGB geometry')
    if n==1:return cv2.resize(x,(576,320),interpolation=cv2.INTER_AREA)
    sy=720//n
    dy=320//n
    y=np.empty((320,576,3),np.uint8)
    def part(i):
        dest=y[i*dy:(i+1)*dy]
        a=cv2.resize(x[i*sy:(i+1)*sy],(576,dy),dst=dest,interpolation=cv2.INTER_AREA)
        if a is not dest:raise ValueError('unexpected output allocation')
    jobs=[pool.submit(part,j) for j in range(1,n)]
    part(0)
    for j in jobs:j.result()
    return y

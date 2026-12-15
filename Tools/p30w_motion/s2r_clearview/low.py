"""Compare depth thresholds and a separate side approach signal. No clearance authority."""
import numpy as np
from .depth import HeightObserver,Observer,world,SCALE,WIDTH,MIN_HEIGHT

NAMES=('high95','all45','all20','high95_side20')
BORDER=.90
CROSS=(np.arange(160)-79.5)/SCALE

class Layers(HeightObserver):
    def __init__(self,reference,deg,grade=(0.,0.)):
        super().__init__(reference,deg,grade)
        self.extra=[Observer(np.zeros((96,160,3),np.uint8)) for _ in range(3)]

    def sample(self,t_ms,depth):
        h,f=world(depth,self.deg)
        h=h+self.g_fwd*f+self.shift
        active=(depth<=self.limit)&(h>.20)&(abs(f)<WIDTH)
        y,x=np.nonzero(active)
        row=np.floor(48+SCALE*f[y,x]).astype(np.int32)
        z=h[y,x]
        def evaluate(det,mask):
            image=np.zeros((96,160,3),np.uint8)
            image[row[mask],x[mask]]=255
            return det.sample(t_ms,image)
        high=evaluate(self.track,z>MIN_HEIGHT)
        medium=evaluate(self.extra[0],z>.45)
        low=evaluate(self.extra[1],z>.20)
        # The old immediate center trigger (|x| <= .85m) cannot fire inside
        # either side strip. Only its four-sample inward test can raise this vote.
        side=evaluate(self.extra[2],(z<=MIN_HEIGHT)&(np.abs(CROSS[x])>=BORDER))
        failed='uncertain' in (high['quality'],side['quality'])
        combined=dict(quality='uncertain' if failed else 'ok',
            warning=int(not failed and (high['warning'] or side['warning'])),
            side=side['warning'],high=high['warning'])
        return dict(zip(NAMES,(high,medium,low,combined)))

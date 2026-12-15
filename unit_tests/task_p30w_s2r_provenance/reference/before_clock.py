class Clock:
    def __init__(self,anchors,ppm):
        self.anchors=anchors
    def project(self,value,received):
        if not self.anchors:raise ValueError('clock_missing')
        a=self.anchors[-1]
        return value-a[0]+a[1],0

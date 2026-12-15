from .imu import Motion
class Track(Motion):
    def step(self,t,active,x,zero):
        return self.tick(t,active,x)

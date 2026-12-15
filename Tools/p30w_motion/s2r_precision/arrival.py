"""Yaw correction during simulated forward approach. No movement after a stop."""
import math


def correct(raw,along,error,permit):
    """Input in m, rad, m/s and rad/s, along and error from the observed pose."""
    if not permit:return [0.,0.,0.]
    if len(raw)!=3 or not all(math.isfinite(x) for x in (*raw,along,error)):
        raise ValueError('invalid observed pose or command')
    cmd=list(raw)
    if abs(error)<=math.radians(.375) or cmd[0]<=0. or not .024<along<.20:return cmd
    weight=min(1.,max(0.,(abs(math.degrees(error))-.375)/.75))*min(1.,(.20-along)/.05)
    cmd[2]+=math.copysign(.14*weight,error)
    cmd[2]*=1.-.8*weight*max(0.,(.055-along)/.031)
    cmd[2]=max(-.65,min(.65,cmd[2]))
    return cmd

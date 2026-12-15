"""Extend the archive only, after the classifier has already produced the delivered sample."""
from s2r_blind import world
original=world.packets

def extended(c,arm,log):
    send=original(c,arm,log)
    def packet(o,b,t,q,p,cam,rng):
        result=send(o,b,t,q,p,cam,rng)
        if t>world.MS and t%100==0:
            code,_,frame=result
            log.append((t,cam,world.sight.interpret(frame),code,frame))
        return result
    return packet

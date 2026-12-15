"""One causal correction for additive map offsets assuming a surveyed start with zero yaw."""
from pathlib import Path
import math
import sys
from .pose import offset


def align(start, first):
    dx, dy = start[0]-first[0], start[1]-first[1]
    w,x,y,z = first[3:7]
    ddeg = -math.degrees(math.atan2(2*(w*z+x*y), w*w+x*x-y*y-z*z))
    return lambda sample: offset(sample, dx, dy, ddeg)


if __name__ == '__main__':
    from .pose_sim import run
    run(*map(Path,sys.argv[1:]), calibrate=align)

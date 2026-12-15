"""Free-running camera clock in the offline simulation."""
def pose_clock(stamp):
    if type(stamp)!=int or stamp < -120 or (stamp+120)%50:raise ValueError('exposure')
    return stamp//20*20

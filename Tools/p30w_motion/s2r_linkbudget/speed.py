"""Independent current-pair secondary + crop branch. No prior image cache."""
def regions(owners,slots,decoded):
    sides=[[],[]]
    for j,(_,seat),obj in zip(owners,slots,decoded,strict=True):
        if type(j)!=int or not 0<=j<=1:raise ValueError('camera')
        sides[j].append(dict(seat=seat,objects=obj))
    return sides

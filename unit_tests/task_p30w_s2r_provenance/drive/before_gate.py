from .drive import estimate

def gated(values, gaps, mode):
    return estimate(values, gaps, "robust")

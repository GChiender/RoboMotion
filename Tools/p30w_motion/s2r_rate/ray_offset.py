"""Finite-depth sensitivity using collision-box centres, not actual optical centres."""
import numpy as np

def move(origin,orientation,model,unit,metres):
    return (unit@model@orientation+(origin@orientation-origin)/metres)@model.T

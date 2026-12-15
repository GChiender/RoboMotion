"""Use simultaneous, calibrated columns. No knowledge of objects, their locations or timing."""
import numpy as np
from .vision import checked,COL,CENTER

def clip(image,background):
    checked(image)
    checked(background)
    return np.where(abs(COL)<=1.8125,image,background)[:,CENTER]

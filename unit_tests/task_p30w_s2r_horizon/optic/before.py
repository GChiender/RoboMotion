"""Direct endpoint checks from frozen images."""
import numpy as np
def center(xy,d):
    return float(np.median(d)),len(d),True

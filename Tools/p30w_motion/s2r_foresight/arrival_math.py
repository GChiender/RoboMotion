"""Independent gate arithmetic and signed offline motion."""
from math import degrees, isfinite, remainder, tau


def limits(position, padding, yaw, angular):
    """Inputs in metres and degrees, absolute errors plus nonnegative pads."""
    if not all(isfinite(x) and x >= 0 for x in (position, padding, yaw, angular)):
        raise ValueError("invalid geometric bound")
    return position + padding <= .080, yaw + angular <= 5.


def drift(start, end):
    """Wrapped change in degrees from two radian headings."""
    return degrees(remainder(end - start, tau))

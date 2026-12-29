"""Initial Gaussian residual exposure from a CDF recursion. No policy or random draws."""

import math
import numpy as np
from review import check
from forward_only import PARAM


def as_cdf(x, sigma):
    x = np.asarray(x, float)
    check(np.isfinite(x).all() and math.isfinite(sigma) and sigma > 0, "invalid CDF")
    interior = (x > -1) & (x < 1)
    out = np.zeros_like(x)
    out[x >= 1] = 1.0
    out[interior] = [
        0.5 * math.erfc(-u / (sigma * math.sqrt(2))) for u in np.arctanh(x[interior])
    ]
    return out


def slew_change(F, G):
    """F and G are CDFs at points separated by exactly one slew, last axis."""
    check(
        F.shape == G.shape
        and F.shape[-1] >= 3
        and np.all((G >= 0) & (G <= 1))
        and np.all((F >= 0) & (F <= 1)),
        "CDF input",
    )
    zero = np.zeros_like(F[..., :1])
    left = np.concatenate((zero, F[..., :-1]), axis=-1)
    right = np.concatenate((F[..., 1:], zero + 1), axis=-1)
    return left * (1 - G) + right * G


def distribution(order):
    sd = PARAM["sigma"]
    c = PARAM["slew_fraction"]
    check(
        c == 0.25 and sd == 0.2 and PARAM["slowdown_ticks"] == 18,
        "unexpected action parameters",
    )
    grid, w = np.polynomial.legendre.leggauss(order)
    x = (np.arange(-4, 4)[:, None] + (grid + 1) / 2).reshape(-1) * c
    weights = np.tile(w, 8) * (c / 2)
    density = np.exp(-0.5 * (np.arctanh(x) / sd) ** 2) / (
        sd * math.sqrt(2 * math.pi) * (1 - x * x)
    )
    check(abs(weights @ density - 1) < 1.0e-10, "quadrature failed")
    # Discontinuities and discrete atoms occur at multiples of c. Quadrature uses
    # open intervals. The separate final rows keep both one-sided CDF limits.
    offsets = np.arange(-8, 9) * c
    y = np.vstack((x[:, None] + offsets[None, :], offsets, offsets))
    G = as_cdf(y, sd)
    F = (y >= 0).astype(float)
    F[-1, 8] = 0.0
    report = []
    for step in range(1, 19):
        # Y is continuous and independent of X_(t-1), so equality at Y-c is null.
        clipped = 2 * float(weights @ (density * F[:-2, 7]))
        F = slew_change(F, G)
        above = 2 * (1 - F[-2, 9])
        at = 2 * (F[-2, 9] - F[-1, 9])
        rms2 = float(weights @ (np.where(x > 0, 4 * x * (1 - F[:-2, 8]), 0)))
        check(
            0 <= clipped <= 1 and 0 <= above <= 1 and 0 <= at <= 1 and 0 <= rms2 <= 1,
            "invalid probabilities",
        )
        report.append(
            dict(
                step=step,
                slew=clipped,
                slew_any=1 - (1 - clipped) ** 16,
                expected_axes=16 * clipped,
                reset_above=above,
                reset_equal=at,
                reset_any=1 - (1 - above) ** 16,
                normalized_rms=math.sqrt(rms2),
                reset_cost=0.1 * rms2,
            )
        )
    return report


def review():
    a, b = distribution(32), distribution(64)
    for x, y in zip(a, b, strict=True):
        check(all(abs(x[k] - y[k]) < 1.0e-10 for k in y), "integral mismatch")
    check(
        abs(b[0]["slew"] - math.erfc(math.atanh(0.25) / 0.2 / math.sqrt(2))) < 1.0e-12,
        "initial mass",
    )
    return b

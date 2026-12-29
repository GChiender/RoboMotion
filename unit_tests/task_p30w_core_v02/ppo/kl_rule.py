"""G03 proposal only. Pure decision, no optimizer, no policy writes."""

import math


def proposed_rate(lr, gaussian_kl, sample_kl):
    """RSL-RL ed23648 adaptive rule, capped at G02 initial rate, G02 hard stop first."""
    if (
        not all(map(math.isfinite, (lr, gaussian_kl, sample_kl)))
        or not 1e-5 <= lr <= 3e-4
        or gaussian_kl < 0
        or sample_kl > 0.03
    ):
        raise FloatingPointError("stop before update")
    if gaussian_kl > 0.02:
        return max(1e-5, lr / 1.5)
    if 0 < gaussian_kl < 0.005:
        return min(3e-4, lr * 1.5)
    return lr

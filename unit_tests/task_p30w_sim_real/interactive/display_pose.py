def display_angles(qpos,reference):
    """Copy qpos into the zero-reference mesh model, preserving the floating base."""
    if qpos.shape!=(23,) or reference.shape!=qpos.shape:
        raise ValueError('expected P30W free base and 16 joint angles')
    out=qpos.copy()
    out[7:]-=reference[7:]
    return out

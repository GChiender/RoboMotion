"""Offline plant-only sensitivity tests. Only the evaluator sees future trajectories."""
import numpy as np


def summarize(state, goal):
    if state.ndim != 2 or state.shape[1] < 13 or len(state) < 71 or not np.isfinite(state).all():
        raise ValueError('trajectory')
    w, x, y, z = state[:, 3:7].T
    yaw = np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    turn = np.rad2deg(yaw-yaw[0])
    goal_error = np.rad2deg(np.arctan2(np.sin(yaw-goal[2]), np.cos(yaw-goal[2])))
    offsets = np.linalg.norm(state[:, :2]-state[0, :2], axis=1)*1000
    speed = np.linalg.norm(state[:, 7:9], axis=1)*1000
    spin = np.linalg.norm(state[:, 10:13], axis=1)
    return dict(turn_deg=turn[-1], goal_deg=goal_error[-1], turn120=turn[6], turn400=turn[20], turn1400=turn[70],
                goal_mm=np.linalg.norm(state[-1, :2]-goal[:2])*1000, max_offset_mm=max(offsets),
                max_displacement_mm=np.linalg.norm(state[1:, :2]-state[1, :2], axis=1).max()*1000,
                max_relative_deg=max(abs(turn[1:]-turn[1])), max_rate=max(abs(state[:, 12])),
                final_rate=state[-1, 12], last500_mm_s=max(speed[-25:]), last500_spin=max(spin[-25:]))

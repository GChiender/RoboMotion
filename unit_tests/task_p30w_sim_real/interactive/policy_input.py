"""Offline CPU inference of the archived P30W default walking and stand networks.

No stand-policy switching, joystick smoothing, hardware transport or training.
See policy_plan.md for the assumptions behind the 53-value observation.
"""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

# Use the two existing Python 3.11 environments. Keep MuJoCo's NumPy first.
sys.path.append("/home/operator/miniconda3/envs/isaaclab/lib/python3.11/site-packages")
try:
    import onnxruntime as ort
    import yaml
finally:
    sys.path.pop()

DEFAULT = (Path.home() / "Workspace/RoboDog/实验/P30W_can3_相机_20261210T055907Z"
           / "主板文件/share/latentos_policy/robot/P30W/C0/HW0D3/locomotion/default")
HASHES = {
    "stand.yaml": "ecb31845b7f8ed5941f1d98968305125dd7c8f4f81d0bcd78096ce5d7868786a",
    "stand.onnx": "8b74548ebbaf83c281b6e4ff0071e012230828b324fdcaacc4cf1324431a68cb",
    "locomotion.yaml": "1d53b7499271766e902f9395bba7d88341e04b21cff683899ac21f307da53e92",
    "policy.yaml": "83faec84b63255a52d113ffc35f14d0e40b1c46b052703511aed7ff9a948f325",
    "policy.onnx": "6c30035d5dd8ec6ab45c872d4eccb7fab9a1403fcf7736f0adf6e5a1dbdc38ba",
}


def _checked(folder, name):
    data = (Path(folder) / name).read_bytes()
    if sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected P30W {name} SHA-256")
    return data


def _vector(values, size):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"Expected a finite vector of length {size}")
    return array


class Actor:
    """All joint inputs and outputs use .names order. Call once per .dt seconds."""

    def __init__(self, folder=DEFAULT, *, stand=False, history_init="repeat"):
        if history_init not in ("repeat", "zero"):
            raise ValueError("unknown observation history initialization")
        name = "stand" if stand else "policy"
        self._init = history_init
        self.size = 12 if stand else 16
        cfg = yaml.safe_load(_checked(folder, name+".yaml"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(_checked(folder, name+".onnx"), opts,
                                             providers=["CPUExecutionProvider"])
        self.names = tuple(cfg["joint_names"])
        self.dt = float(cfg["dt"])
        self.q0 = _vector(cfg["default_joint_pos"], self.size)
        self.q0.setflags(write=False)
        self._mit = np.column_stack((self.q0, cfg["default_joint_vel"], cfg["default_joint_torque"],
                                     cfg["joint_kp"], cfg["joint_kd"], cfg["max_effort"]))
        self._pos_scale = cfg["action_pos_scale"]
        self._vel_scale = 0.0 if stand else cfg["action_vel_scale"]
        self._obs_limit = cfg["clip_obs"]
        self._action_limit = cfg["clip_actions"]
        self._length = cfg["obs_history_length"]["vae_obs"]
        self._fields = cfg["input_obs_names_map"]["actor_obs"]
        self._scales = cfg["input_obs_scales_map"]["actor_obs"]
        self.reset()

    def reset(self):
        self._history = None
        self._previous = np.zeros(self.size)

    def previous_action(self, mit):
        """Invert the active fields of the immediately preceding MIT command."""
        if mit.shape != (self.size, 6) or not np.isfinite(mit).all():
            raise ValueError("invalid preceding command")
        action = (mit[:, 0] - self.q0) / self._pos_scale
        if self.size == 16:
            action[12:] = (mit[12:, 1] - self._mit[12:, 1]) / self._vel_scale
        return action

    def step(self, omega, gravity, q, dq, command, *, previous=None):
        """Body rad/s, unit down, rad, rad/s, desired [m/s,m/s,rad/s] -> MIT rows in network order."""
        gravity = _vector(gravity, 3)
        if abs(np.linalg.norm(gravity) - 1.) > 1e-3:
            raise ValueError("Expected body-frame unit gravity")
        signals = {
            "base_ang_vel_nad": _vector(omega, 3),
            "projected_gravity_nad": gravity,
            "joint_pos_rel_nad": _vector(q, self.size)[:12] - self.q0[:12],
            "joint_vel_rel_nad": _vector(dq, self.size) - self._mit[:, 1],
            "actions_gt": self._previous if previous is None else _vector(previous, self.size),
            "base_commands_gt": _vector(command, 3),
        }
        obs = np.concatenate([signals[k] * self._scales[k] for k in self._fields])
        frame = np.clip(obs, -self._obs_limit, self._obs_limit).astype(np.float32)
        # The default YAML gives actor and VAE the same fields and scales.
        if self._history is None:
            history = np.tile(frame, (self._length, 1))
            if self._init == "zero":
                history[:-1] = 0.
        else:
            history = np.vstack((self._history[1:], frame))
        outputs = self._session.run(["actions"], {"actor_obs": frame[None, :],
                                                  "vae_obs": history.reshape(1, -1)})
        raw = np.asarray(outputs[0], dtype=np.float64)
        if raw.shape != (1, self.size) or not np.isfinite(raw).all():
            raise ValueError("Invalid P30W ONNX output")
        action = np.clip(raw[0], -self._action_limit, self._action_limit)
        result = self._mit.copy()
        result[:12, 0] += self._pos_scale * action[:12]
        result[12:, 1] += self._vel_scale * action[12:]
        self._previous, self._history = action, history
        return result

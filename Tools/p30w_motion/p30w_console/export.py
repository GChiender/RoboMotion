"""One applied policy request and the following simulated state per complete step."""

AXES = [
    side + "_" + part
    for part in ("hip", "thigh", "calf", "wheel")
    for side in ("FL", "FR", "RL", "RR")
]


def csv_rows(site, case, mode, states, actions, mits):
    if not actions or len(states) != len(actions) + 1 or len(actions) != len(mits):
        raise ValueError("empty or incomplete")
    fields = [
        "site",
        "case",
        "mode",
        "cmd_ms",
        "state_ms",
        "step_index",
        "cmd_vx_m_s",
        "cmd_vy_m_s",
        "cmd_wz_rad_s",
        "req_vx_m_s",
        "req_vy_m_s",
        "req_wz_rad_s",
        "base_x_m",
        "base_y_m",
        "base_z_m",
        "qw",
        "qx",
        "qy",
        "qz",
        "vx",
        "vy",
        "vz",
        "gyro_x",
        "gyro_y",
        "gyro_z",
        "heading_rad",
    ]
    fields += [name + "_" + k for k in ("q", "dq") for name in AXES]
    fields += [
        name + "_" + k
        for name in AXES
        for k in ("target_q", "target_dq", "ff", "kp", "kd", "limit")
    ]
    yield fields
    for n, (s, a, m) in enumerate(zip(states[1:], actions, mits, strict=True)):
        if (
            a[0] != n * 20
            or len(s) != 46
            or len(a) != 8
            or len(m) != 16
            or any(len(j) != 6 for j in m)
        ):
            raise ValueError("time or channels")
        yield [
            site,
            case,
            mode,
            a[0],
            a[0] + 20,
            *a[1:],
            *s[:13],
            s[-1],
            *s[13:45],
            *(v for axis in m for v in axis),
        ]


def manual_inputs(rows):
    """Validate only commands from a local manual CSV. No joint state is injected."""
    from .control import LINEAR, ANGULAR, OTHER_MAX

    if not 2 <= len(rows) <= 30000 or len(rows[0]) != 154:
        raise ValueError("manual recording size")
    site = rows[1][0] if rows[1] else ""
    commands = []
    for n, row in enumerate(rows[1:]):
        prefix = [site, "clear", "manual", str(n * 20), str(n * 20 + 20), "-1"]
        if len(row) != len(rows[0]) or row[:6] != prefix:
            raise ValueError("expected a continuous manual session")
        # JavaScript sends whole numbers as integers, including both speed endpoints.
        req = tuple(
            int(text) if text in ("0", "1") else float(text) for text in row[9:12]
        )
        vx, vy, w = req
        if (
            (vx and vy)
            or abs(vx) not in LINEAR
            or vx < -OTHER_MAX
            or abs(vy) > OTHER_MAX
            or abs(vy) not in LINEAR
            or abs(w) not in ANGULAR
        ):
            raise ValueError("unknown manual request")
        commands.append(req)
    return site, commands

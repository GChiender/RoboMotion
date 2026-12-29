"""Attribute an offline zero request to an entry in the same view.

Use nanoseconds on one monotonic clock. Keep both camera streams in order.
A previous stop or a stop triggered by another view cannot measure this
entry. Latency ends at the request, not at a physical halt. The caller
supplies the entry markers. No captured frames or field labels are included.
"""

MS = 1_000_000


def clip(data, camera, seq):
    (t,) = (dt for dt, m, _, _ in data if (m["camera"], m["sequence"]) == (camera, seq))
    selected = [q for q in data if -450 * MS <= q[0] - t <= 700 * MS]
    return [(dt - selected[0][0], m, b, other) for dt, m, b, other in selected]


def measure(*, camera, first_cam, first_target, partial, body, call, person):
    if not person:
        outcome = "no_visual_zero"
    elif first_target < partial:
        outcome = "prior"
    elif first_cam != camera:
        outcome = "other_view"
    else:
        outcome = "same_view"
    return dict(
        outcome=outcome,
        partial_call_ms=(call - partial) / MS if outcome == "same_view" else None,
        body_call_ms=(call - body) / MS
        if outcome == "same_view" and first_target >= body
        else None,
    )

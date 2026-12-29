"""Accept only an unambiguous, fresh-frame clearance from the final decision interface."""

_FIELDS = frozenset(
    (
        "kind",
        "frame",
        "received_ns",
        "latency_ns",
        "command",
        "reason",
        "door",
        "visit",
        "effects",
        "late",
    )
)


def clearance(row, now):
    # A shadow result, recording, heartbeat, door event or new schema must not
    # silently become a real clearance. Do not pull fields out of nested data.
    if type(row) is not dict or len(row) != len(_FIELDS):
        return None, None, False
    frame = row.get("frame")
    received, latency = row.get("received_ns"), row.get("latency_ns")
    if (
        type(frame) is not int
        or not 0 <= frame < 2**63
        or type(received) is not int
        or type(latency) is not int
        or not 0 <= latency < received <= now
    ):
        return None, None, False
    allowed = (
        row.keys() == _FIELDS
        and type(row["kind"]) is str
        and row["kind"] == "frame"
        and type(row["command"]) is str
        and row["command"] == "ADVANCE"
        and type(row["reason"]) is str
        and row["reason"] == "clear"
        and row["late"] is False
        and row["door"] is None
        and row["visit"] is None
        and type(row["effects"]) in (tuple, list)
        and not row["effects"]
    )
    return frame, received - latency, allowed

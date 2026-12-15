"""Synchronous commit check for changes after the camera exposures."""
def decide_current(gate, now_ms, map_ms, version, blocked, still=True):
    """Consume evidence, rejecting noncontemporaneous map snapshots.

    The caller must obtain a current authoritative map using the same clock
    as the decision. A timestamp alone cannot guarantee atomic dispatch.
    """
    result=gate.decide(now_ms, map_ms, version, blocked, still)
    if result['decision']!='hold' and map_ms!=now_ms:
        return dict(result,decision='hold',reason='map_not_current')
    return result

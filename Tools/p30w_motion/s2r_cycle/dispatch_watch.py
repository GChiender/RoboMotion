"""Offline latching input for P30W Dispatch.tick(connected=...).

Use a new instance per independent simulated mission. Every local tick must call
check before dispatch. Heartbeat time is a trusted local reception timestamp,
never a model-supplied clock. No timers, network connections or actuator effects.
"""


class GPTWatch:
    MAX_AGE_MS=200
    MAX_GAP_MS=250  # Match the installed v3 observation guard.

    def __init__(self):
        self._failure=None
        self._tick=None
        self._heartbeat=None

    @property
    def reason(self):
        return self._failure

    def check(self,t_ms,heartbeat_ms,gpt_ok=True,connected=True):
        """Return False forever after the first invalid sample, including missing evidence."""
        if self._failure is not None:
            return False
        if connected is not True:
            self._failure='link_down'
        elif gpt_ok is not True:
            self._failure='gpt_down'
        elif type(t_ms) is not int or not 0<=t_ms<2**53:
            self._failure='clock_invalid'
        elif self._tick is not None and not 0<t_ms-self._tick<=self.MAX_GAP_MS:
            self._failure='tick_gap_or_replay'
        elif type(heartbeat_ms) is not int or not 0<=heartbeat_ms<=t_ms:
            self._failure='missing_or_invalid'
        elif self._heartbeat is not None and heartbeat_ms<self._heartbeat:
            self._failure='heartbeat_regression'
        elif t_ms-heartbeat_ms>self.MAX_AGE_MS:
            self._failure='expired'
        else:
            self._tick=t_ms
            self._heartbeat=heartbeat_ms
        return self._failure is None

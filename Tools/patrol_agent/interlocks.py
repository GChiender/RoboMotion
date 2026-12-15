"""Local offline interlocks. Effects are records only, never actuator or API calls.

The caller supplies independent monotonic ticks, including during a model outage.
An absent or delayed stream must be surfaced by a local watchdog in a live system.
The synthetic 250/500/3000 ms budgets are not hardware or vendor specifications.
"""
from dataclasses import asdict, dataclass, field

CLEAR_MS = 2000
MAX_GAP_MS = 250
RENEW_MS = 500
OPEN_TIMEOUT_MS = 3000
CHECKPOINT_VERSION = 3
_FLAGS = ('fresh', 'pose_ok', 'depth_ok', 'visible', 'person', 'occupied',
          'healthy', 'connected', 'estop')


@dataclass
class Guard:
    """One instance per robot, driven serially by the local observation stream."""
    last_ms: int | None = None
    blocked: bool = False
    clear_since: int | None = None
    fault: str | None = None
    door: str | None = None
    visit: str | None = None
    opened_ms: int | None = None
    sent_ms: int | None = None
    crossing: bool = False
    sensor_doors: list[str] = field(default_factory=list)
    completed: dict = field(default_factory=dict)
    checkpoint_version: int = CHECKPOINT_VERSION
    gate_only: bool = False

    def snapshot(self):
        return asdict(self)

    @classmethod
    def restore(cls, data):
        """Restore the trusted local checkpoint, never a model's JSON response."""
        version = data.get('checkpoint_version', 1)
        if type(version) is not int or version not in (1, 2, CHECKPOINT_VERSION):
            raise ValueError('unsupported guard checkpoint version')
        guard = cls(**data)
        if version < CHECKPOINT_VERSION:
            # Older policies could release on detector negatives or miss a person
            # during a simultaneous sensor fault. Re-establish path clearance once.
            guard.blocked, guard.gate_only = True, False
            guard.checkpoint_version = CHECKPOINT_VERSION
        guard.completed = dict(guard.completed)
        guard.sensor_doors = list(guard.sensor_doors)
        guard.clear_since = None  # never count downtime as a clear observation
        return guard

    def step(self, obs, *, door=None, visit=None):
        now = obs.get('t_ms') if isinstance(obs, dict) else None
        effects = []

        def finish(status, reason):
            if status == 'REVIEW':
                self.fault = self.fault or reason
                reason = self.fault
            if status in ('HOLD', 'REVIEW'):
                effects.append('STOP')
            if status == 'REVIEW':
                effects.append('ALERT')
            # Crossing owns its hold independently of robot motion or GPT.
            if (self.visit is not None and (self.crossing or not self.fault)
                    and type(now) is int and now - self.sent_ms >= RENEW_MS):
                effects.append('RENEW_OPEN')
                self.sent_ms = now
            return {'status': status, 'reason': reason, 'effects': effects}

        # Faults keep their priority in the response, but must not erase an explicit
        # local hazard. Reset the clearance interval even when this tick returns REVIEW.
        path_hazard = isinstance(obs, dict) and (obs.get('person') is True
                or obs.get('occupied') is True or obs.get('visible') is False)
        if path_hazard:
            self.blocked, self.clear_since, self.gate_only = True, None, False
        if type(now) is not int or now < 0 or (self.last_ms is not None and now <= self.last_ms):
            return finish('REVIEW', 'clock_invalid')
        previous, self.last_ms = self.last_ms, now
        if previous is not None and now - previous > MAX_GAP_MS:
            return finish('REVIEW', 'observation_gap')
        if self.fault:
            return finish('REVIEW', self.fault)
        if any(type(obs.get(k)) is not bool for k in _FLAGS):
            return finish('REVIEW', 'invalid_observation')
        if obs['estop']:
            return finish('REVIEW', 'estop')
        for k in ('healthy', 'pose_ok', 'fresh', 'depth_ok', 'connected'):
            if not obs[k]:
                return finish('REVIEW', 'lost_' + k)
        if self.visit is not None:
            if (door, visit) != (self.door, self.visit):
                return finish('REVIEW', 'visit_changed')
            if not self.crossing and now - self.opened_ms >= OPEN_TIMEOUT_MS:
                return finish('REVIEW', 'open_timeout')
        elif door is not None or visit is not None:
            if door not in ('A', 'B') or not isinstance(visit, str) or not visit.strip():
                return finish('REVIEW', 'invalid_visit')
            if visit in self.completed and self.completed[visit] != door:
                return finish('REVIEW', 'visit_conflict')

        ack = obs.get('gate')
        matches = (isinstance(ack, dict) and ack.get('door') == door
                   and ack.get('visit') == visit and ack.get('fresh') is True)
        if (door is not None and matches and type(ack.get('zone_clear')) is bool
                and door not in self.sensor_doors):
            self.sensor_doors.append(door)
        has_sensor = door in self.sensor_doors
        if self.crossing:
            if not matches or not all(ack.get(k) is True for k in ('full', 'held', 'width_ok')):
                return finish('REVIEW', 'lost_gate_proof')
            if (type(ack.get('tail_clear')) is not bool or type(ack.get('clear')) is not bool
                    or (has_sensor and type(ack.get('zone_clear')) is not bool)
                    or (ack.get('zone_clear') is not None and type(ack['zone_clear']) is not bool)):
                return finish('REVIEW', 'invalid_gate_proof')
            if ack['tail_clear'] and has_sensor and not ack['zone_clear']:
                return finish('REVIEW', 'zone_conflict')

        if path_hazard:
            reason = 'person' if obs['person'] else 'occluded' if not obs['visible'] else 'occupied'
            return finish('HOLD', reason)
        if self.crossing and not ack['clear']:
            if not self.blocked:
                self.gate_only = True
            self.blocked, self.clear_since = True, None
            return finish('HOLD', 'occupied')
        if self.blocked:
            # Independent path-clear measurement aligned to this observation tick.
            # A current person-negative frame may carry an older clearance sample.
            stamp = obs.get('clearance_observed_ms')
            gate_clear = self.gate_only and self.crossing  # matching fresh ack checked above
            path_clear = (obs.get('clearance_source') == 'corridor_range'
                          and obs.get('clearance_clock') == 'observation'
                          and obs.get('clearance_confirmed') is True
                          and type(stamp) is int and stamp == now)
            if not (gate_clear or path_clear):
                self.clear_since = None
                return finish('HOLD', 'await_clearance')
            if self.clear_since is None:
                self.clear_since = now
            if now - self.clear_since < CLEAR_MS:
                return finish('HOLD', 'wait_clear')
            self.blocked, self.clear_since, self.gate_only = False, None, False
        if door is None:
            return finish('READY', 'clear')
        if self.visit is None:
            if visit in self.completed:
                return finish('CLEARED', 'already_cleared')
            if obs.get('stopped') is not True:
                return finish('HOLD', 'await_stop')
            self.door, self.visit = door, visit
            self.opened_ms = self.sent_ms = now
            effects.append('REQUEST_OPEN')
            return finish('HOLD', 'requested')

        if not self.crossing:
            if not matches or not all(ack.get(k) is True for k in ('full', 'held', 'width_ok', 'clear')):
                return finish('HOLD', 'await_gate')
            if (has_sensor or ack.get('zone_clear') is not None) and ack.get('zone_clear') is not True:
                return finish('HOLD', 'await_zone')
            if ack.get('tail_clear') is not False:
                return finish('REVIEW', 'invalid_entry_tail')
            self.crossing = True
        elif ack['tail_clear']:
            self.completed[visit] = door
            self.door = self.visit = self.opened_ms = self.sent_ms = None
            self.crossing = False
            effects.append('STOP_RENEW')
            return finish('CLEARED', 'tail_clear')
        return finish('CROSS', 'gate_open')

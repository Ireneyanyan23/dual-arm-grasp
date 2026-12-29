"""Safety state machine and limit checks shared by simulation and real robot.

Design rules:
- Any anomaly may transition only toward HOLD or ESTOP, never directly to
  EXECUTING.
- Leaving ESTOP requires explicit manual acknowledgment (RECOVER -> IDLE).
- The watchdog is checked on every tick; a missing heartbeat during EXECUTING
  forces HOLD.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Mapping


class State(str, Enum):
    IDLE = "IDLE"
    ARMED = "ARMED"
    EXECUTING = "EXECUTING"
    HOLD = "HOLD"
    ESTOP = "ESTOP"
    RECOVER = "RECOVER"


class Event(str, Enum):
    ARM = "ARM"
    DISARM = "DISARM"
    START = "START"
    COMPLETE = "COMPLETE"
    HOLD = "HOLD"
    RESUME = "RESUME"
    ESTOP = "ESTOP"
    ACK_RECOVER = "ACK_RECOVER"


ALLOWED: dict[State, set[Event]] = {
    State.IDLE: {Event.ARM, Event.ESTOP},
    State.ARMED: {Event.DISARM, Event.START, Event.ESTOP},
    State.EXECUTING: {Event.COMPLETE, Event.HOLD, Event.ESTOP},
    State.HOLD: {Event.RESUME, Event.ESTOP, Event.DISARM},
    State.ESTOP: {Event.ACK_RECOVER},
    State.RECOVER: {Event.DISARM},
}


@dataclass
class SafetyLimits:
    joint_min: Mapping[str, Iterable[float]] = field(default_factory=dict)
    joint_max: Mapping[str, Iterable[float]] = field(default_factory=dict)
    max_velocity_scale: float = 1.0
    max_force_n: float = 60.0
    watchdog_timeout_s: float = 0.2


class SafetyMonitor:
    def __init__(self, limits: SafetyLimits = SafetyLimits()) -> None:
        self.limits = limits
        self.state = State.IDLE
        self.last_event: Event | None = None
        self.last_fault: str = ""
        self.last_heartbeat: float = 0.0
        self._manual_ack = False

    def dispatch(self, event: Event) -> bool:
        if event not in ALLOWED[self.state]:
            return False
        if event is Event.ESTOP:
            self.state = State.ESTOP
            self.last_fault = "E_STOP"
        elif event is Event.ACK_RECOVER:
            self.state = State.RECOVER
            self._manual_ack = True
        else:
            transition = {
                Event.ARM: State.ARMED,
                Event.DISARM: State.IDLE,
                Event.START: State.EXECUTING,
                Event.COMPLETE: State.ARMED,
                Event.HOLD: State.HOLD,
                Event.RESUME: State.EXECUTING,
            }
            self.state = transition[event]
            if event is Event.DISARM:
                self.last_fault = ""
        self.last_event = event
        return True

    def heartbeat(self, now_s: float) -> None:
        self.last_heartbeat = now_s

    def check_joints(self, group: str, positions: Iterable[float]) -> bool:
        lo = self.limits.joint_min.get(group)
        hi = self.limits.joint_max.get(group)
        if lo is None or hi is None:
            return True
        return all(a <= v <= b for v, a, b in zip(positions, lo, hi))

    def check_force(self, force_n: float) -> bool:
        return force_n <= self.limits.max_force_n

    def check_velocity_scale(self, scale: float) -> bool:
        return 0.0 <= scale <= self.limits.max_velocity_scale

    def tick(self, now_s: float, *, joints: dict[str, Iterable[float]] | None = None,
             force_n: float = 0.0, velocity_scale: float = 1.0,
             hardware_estop: bool = False) -> str:
        """Evaluate all safety inputs; return 'OK', 'HOLD' or 'ESTOP'."""
        if hardware_estop:
            self.dispatch(Event.ESTOP)
            self.last_fault = "HARDWARE_ESTOP"
            return "ESTOP"

        if self.state in (State.IDLE, State.ESTOP, State.RECOVER):
            return self.state.value

        for group, pos in (joints or {}).items():
            if not self.check_joints(group, pos):
                self.dispatch(Event.HOLD)
                self.last_fault = f"JOINT_LIMIT:{group}"
                return "HOLD"
        if not self.check_force(force_n):
            self.dispatch(Event.HOLD)
            self.last_fault = "FORCE_LIMIT"
            return "HOLD"
        if (self.state is State.EXECUTING
                and now_s - self.last_heartbeat > self.limits.watchdog_timeout_s):
            self.dispatch(Event.HOLD)
            self.last_fault = "WATCHDOG_TIMEOUT"
            return "HOLD"
        if not self.check_velocity_scale(velocity_scale):
            self.dispatch(Event.HOLD)
            self.last_fault = "VELOCITY_LIMIT"
            return "HOLD"
        return "OK"

    def reset_from_estop(self) -> bool:
        """Manual confirmation is required to leave ESTOP."""
        if self.state is not State.ESTOP:
            return False
        self.dispatch(Event.ACK_RECOVER)
        return self.dispatch(Event.DISARM) and self._manual_ack

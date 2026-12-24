"""
command_mapper.py -- DecisionOutput (project units) -> AdasCommand (9-byte protocol fields).

This is a units-and-semantics adapter only; it makes no control decision of its own.

    protocol field       source                                    conversion
    steering_angle_deg   DecisionOutput.steer_rad (+ = LEFT)       -degrees(steer_rad)   (protocol + = RIGHT)
    speed_kmh            DecisionOutput.speed_mps                   x 3.6                 (0.30 m/s -> 1.08 km/h -> raw 108)
    brake_percent        commanded speed                            100 when the layer commands a stop
                                                                    (speed 0 from BRAKE threat, perception
                                                                    failure, invalid path/HOLD), else 0
    control_flags        threat level                               bit0 AUTONOMOUS always
                                                                    bit1 TTC_WARNING  threat CAUTION or BRAKE
                                                                    bit3 AEB_ACTIVE   threat BRAKE (confirmed)
                                                                    bit2 LANE_DEPARTURE never set: the decision
                                                                    layer has no lane-departure warning output

Why brake is binary: the decision layer produces a speed, not a deceleration demand. On the rev-3 car
the STM32 realises "brake" as motor PWM 0 with the H-bridge in its brake state, so a percentage
between 0 and 100 has no physical meaning yet. It is kept as 0/100 rather than invented.
"""
from __future__ import annotations

import math

from adas_uart_protocol import AdasCommand, ControlFlags

STEER_LIMIT_DEG = 30.0      # report Table 6-2 / PurePursuitConfig.max_steer (protocol allows +/-45)
STOP_EPS_MPS = 1e-6


def to_command(out) -> AdasCommand:
    """Map one DecisionOutput (decision_layer.py) to protocol fields."""
    steer_deg_right = -math.degrees(out.steer_rad if out.valid else 0.0)
    steer_deg_right = max(-STEER_LIMIT_DEG, min(STEER_LIMIT_DEG, steer_deg_right))
    speed = max(0.0, float(out.speed_mps))
    stop = speed <= STOP_EPS_MPS
    flags = ControlFlags.AUTONOMOUS_MODE
    if out.threat in ("CAUTION", "BRAKE"):
        flags |= ControlFlags.TTC_WARNING
    if out.threat == "BRAKE":
        flags |= ControlFlags.AEB_ACTIVE
    return AdasCommand(steering_angle_deg=steer_deg_right,
                       brake_percent=100 if stop else 0,
                       speed_kmh=0.0 if stop else speed * 3.6,
                       flags=int(flags))


def stop_command() -> AdasCommand:
    """Commanded stop used when no fresh decision exists (stale perception, shutdown).
    Steering centred, speed 0, brake 100, AUTONOMOUS only (not an emergency stop: no latch)."""
    return AdasCommand(steering_angle_deg=0.0, brake_percent=100, speed_kmh=0.0,
                       flags=int(ControlFlags.AUTONOMOUS_MODE))

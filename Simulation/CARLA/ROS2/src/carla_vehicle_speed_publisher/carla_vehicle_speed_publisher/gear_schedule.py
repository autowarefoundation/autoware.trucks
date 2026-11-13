"""Reference transmission shift schedule for the direct-control tick owner.

CARLA's automatic gearbox decides on the simulated *engine* speed, which spikes while the clutch slips
at launch: the truck climbs from gear 1 to gear 8 in 3.4 s (below 5 m/s) and then stays in the 1.0 ratio
with the engine at 230-490 rpm, below the torque curve.  The real transmission shifts on the *output
shaft* speed (reference `UPSHIFT_TRANS_TABLE` / `DOWNSHIFT_TRANS_TABLE`, the reference parameter mapping to CARLA (not included in this repository)), which depends only on road speed.  This module reproduces that schedule and the tick owner
sends the chosen gear with `manual_gear_shift`.

Physical gears 5..12 of the reference transmission are CARLA gears 1..8 (reference `min_shift = 5`).
"""
import math

# Throttle axes of the reference tables.
UP_THROTTLE = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
DOWN_THROTTLE = (0.0, 0.04, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

# Output-shaft rpm.  Key = CARLA gear being left (physical gear = key + 4); copied unchanged from the reference tables.
UP_RPM = {
    1: (200, 200, 200, 200, 240, 240, 240, 249, 240, 240, 240),   # 5->6
    2: (240, 240, 240, 240, 240, 240, 240, 249, 240, 240, 240),   # 6->7
    3: (310, 310, 310, 310, 310, 340, 340, 340, 340, 340, 340),   # 7->8
    4: (410, 410, 410, 410, 410, 410, 410, 415, 420, 420, 420),   # 8->9
    5: (540, 540, 540, 540, 540, 540, 540, 540, 554, 580, 580),   # 9->10
    6: (730, 730, 730, 730, 730, 730, 730, 740, 740, 790, 790),   # 10->11
    7: (940, 940, 940, 940, 940, 940, 940, 940, 940, 940, 940),   # 11->12
}
DOWN_RPM = {
    2: (180,) * 12,                                                              # 6->5
    3: (220,) * 12,                                                              # 7->6
    4: (290, 290, 290, 290, 290, 290, 310, 310, 310, 310, 310, 310),             # 8->7
    5: (380, 380, 380, 380, 380, 380, 350, 350, 350, 350, 350, 350),             # 9->8
    6: (475,) * 12,                                                              # 10->9
    7: (646, 646, 646, 646, 646, 640, 700, 700, 700, 700, 700, 700),             # 11->10
    8: (840,) * 12,                                                              # 12->11
}
FIRST_GEAR, TOP_GEAR = 1, 8


def _interp(axis, values, x):
    x = min(max(x, axis[0]), axis[-1])
    for i in range(1, len(axis)):
        if x <= axis[i]:
            f = (x - axis[i - 1]) / (axis[i] - axis[i - 1])
            return values[i - 1] + f * (values[i] - values[i - 1])
    return values[-1]


def up_threshold_rpm(gear, throttle):
    return _interp(UP_THROTTLE, UP_RPM[gear], throttle)


def down_threshold_rpm(gear, throttle):
    return _interp(DOWN_THROTTLE, DOWN_RPM[gear], throttle)


class GearSchedule:
    """Stateful shift logic; call update() once per tick."""

    def __init__(self, min_dwell_s=0.4, wheel_radius_m=0.52175, final_ratio=2.69, on_shift=None):
        if not (math.isfinite(min_dwell_s) and 0.0 <= min_dwell_s <= 5.0):
            raise ValueError('gear_schedule.min_dwell_s must be in [0, 5]')
        if not (wheel_radius_m > 0.0 and final_ratio > 0.0):
            raise ValueError('wheel radius and final ratio must be positive')
        self.min_dwell_s = min_dwell_s
        self.wheel_radius_m = wheel_radius_m
        self.final_ratio = final_ratio
        self.on_shift = on_shift
        self.gear = FIRST_GEAR
        self.since_shift_s = math.inf

    @classmethod
    def from_json(cls, options, on_shift=None):
        """None unless the rig enables it."""
        if not options or not options.get('enabled', False):
            return None
        unknown = set(options) - {'enabled', 'min_dwell_s', 'wheel_radius_m', 'final_ratio', '_note'}
        if unknown:
            raise ValueError('unknown gear_schedule keys: %s' % sorted(unknown))
        return cls(min_dwell_s=float(options.get('min_dwell_s', 0.4)),
                   wheel_radius_m=float(options.get('wheel_radius_m', 0.52175)),
                   final_ratio=float(options.get('final_ratio', 2.69)), on_shift=on_shift)

    def output_rpm(self, speed_mps):
        return abs(speed_mps) / self.wheel_radius_m * 60.0 / (2.0 * math.pi) * self.final_ratio

    def update(self, dt_s, speed_mps, throttle, brake):
        """Return the CARLA gear (1..8) for this tick."""
        self.since_shift_s += max(0.0, dt_s)
        rpm = self.output_rpm(speed_mps)
        demand = 0.0 if brake > 0.02 else min(1.0, max(0.0, throttle))
        if abs(speed_mps) < 0.3 and demand < 0.05:
            self._set(FIRST_GEAR, speed_mps, rpm, demand, force=True)       # standstill: launch gear
        elif self.since_shift_s >= self.min_dwell_s:
            if self.gear < TOP_GEAR and rpm > up_threshold_rpm(self.gear, demand):
                self._set(self.gear + 1, speed_mps, rpm, demand)
            elif self.gear > FIRST_GEAR and rpm < down_threshold_rpm(self.gear, demand):
                self._set(self.gear - 1, speed_mps, rpm, demand)
        return self.gear

    def _set(self, gear, speed_mps, rpm, demand, force=False):
        if gear == self.gear:
            return
        old, self.gear = self.gear, gear
        self.since_shift_s = 0.0 if not force else self.since_shift_s
        if self.on_shift is not None:
            self.on_shift(old, gear, speed_mps, rpm, demand)

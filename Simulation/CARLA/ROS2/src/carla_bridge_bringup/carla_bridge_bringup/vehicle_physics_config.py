"""Validation of the optional ``physics`` block of a rig JSON.

Pure Python (no carla import) so it can be unit-tested without a simulator.

Every key the loader understands is listed here. Any other key is rejected: the
old loader ignored unknown keys silently, which hid a real failure. Keys that
start with "_" are free-form notes and are ignored.

Units follow the CARLA 0.9.16 Python API documentation:
  torque_curve      [[rpm, N*m], ...]
  steering_curve    [[forward speed, max steering ratio], ...]   (speed unit not documented)
  forward_gears     [{"ratio", "down_ratio", "up_ratio"}, ...]    (up/down = rpm / max_rpm)
  wheels.radius     centimetres
  wheels.max_steer_angle  degrees
"""
import math

SCALAR_RULES = {
    # key: (lower bound, bound is inclusive)
    "mass": (0.0, False),
    "drag_coefficient": (0.0, True),
    "max_rpm": (0.0, False),
    "final_ratio": (0.0, False),
    "gear_switch_time": (0.0, True),
    "clutch_strength": (0.0, True),
    "moi": (0.0, False),
    "damping_rate_full_throttle": (0.0, True),
    "damping_rate_zero_throttle_clutch_engaged": (0.0, True),
    "damping_rate_zero_throttle_clutch_disengaged": (0.0, True),
}
BOOL_KEYS = ("use_gear_autobox", "use_sweep_wheel_collision")
WHEEL_RULES = {
    # field: (lower bound, bound is inclusive, upper bound or None)
    "tire_friction": (0.0, True, None),
    "damping_rate": (0.0, True, None),
    "long_stiff_value": (0.0, True, None),
    "lat_stiff_value": (0.0, True, None),
    "lat_stiff_max_load": (0.0, True, None),
    "max_brake_torque": (0.0, True, None),
    "max_handbrake_torque": (0.0, True, None),
    "radius": (0.0, False, None),
    "max_steer_angle": (0.0, True, 90.0),
}
WHEEL_GROUP_KEYS = ("wheels", "front_wheels", "wheels_by_index")
KNOWN_KEYS = (set(SCALAR_RULES) | set(BOOL_KEYS) | set(WHEEL_GROUP_KEYS)
              | {"center_of_mass", "torque_curve", "steering_curve", "forward_gears"})


class PhysicsConfigError(ValueError):
    """The physics block is inconsistent; the message names the offending key."""


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PhysicsConfigError("%s must be a finite number, got %r" % (name, value))
    return float(value)


def _bounded(value, name, lower, inclusive, upper=None):
    value = _number(value, name)
    if value < lower or (value == lower and not inclusive):
        raise PhysicsConfigError("%s must be %s %g, got %g"
                                 % (name, ">=" if inclusive else ">", lower, value))
    if upper is not None and value > upper:
        raise PhysicsConfigError("%s must be <= %g, got %g" % (name, upper, value))
    return value


def parse_curve(points, name, min_points=2):
    """[[x, y], ...] -> [(x, y), ...] with x >= 0 and strictly increasing."""
    if not isinstance(points, (list, tuple)) or len(points) < min_points:
        raise PhysicsConfigError("%s must be a list of at least %d [x, y] points"
                                 % (name, min_points))
    out = []
    for i, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise PhysicsConfigError("%s[%d] must be [x, y], got %r" % (name, i, point))
        x = _bounded(point[0], "%s[%d].x" % (name, i), 0.0, True)
        y = _number(point[1], "%s[%d].y" % (name, i))
        if out and x <= out[-1][0]:
            raise PhysicsConfigError("%s x values must be strictly increasing (point %d)"
                                     % (name, i))
        out.append((x, y))
    return out


def parse_torque_curve(points):
    curve = parse_curve(points, "torque_curve")
    for i, (_, torque) in enumerate(curve):
        if torque < 0.0:
            raise PhysicsConfigError("torque_curve[%d].y (N*m) must be >= 0, got %g" % (i, torque))
    if not any(torque > 0.0 for _, torque in curve):
        raise PhysicsConfigError("torque_curve must contain at least one positive torque")
    return curve


def parse_steering_curve(points):
    curve = parse_curve(points, "steering_curve")
    for i, (_, ratio) in enumerate(curve):
        if not 0.0 < ratio <= 1.0:
            raise PhysicsConfigError("steering_curve[%d].y (ratio) must be in (0, 1], got %g"
                                     % (i, ratio))
    return curve


def parse_forward_gears(gears):
    """[{"ratio", "down_ratio", "up_ratio"}, ...] -> [(ratio, down, up), ...]."""
    if not isinstance(gears, (list, tuple)) or not gears:
        raise PhysicsConfigError("forward_gears must be a non-empty list")
    out = []
    for i, gear in enumerate(gears):
        label = "forward_gears[%d]" % i
        if not isinstance(gear, dict):
            raise PhysicsConfigError("%s must be an object with ratio/down_ratio/up_ratio" % label)
        missing = [k for k in ("ratio", "down_ratio", "up_ratio") if k not in gear]
        if missing:
            raise PhysicsConfigError("%s is missing %s" % (label, missing))
        extra = [k for k in gear if k not in ("ratio", "down_ratio", "up_ratio")
                 and not str(k).startswith("_")]
        if extra:
            raise PhysicsConfigError("%s has unknown keys %s" % (label, extra))
        ratio = _bounded(gear["ratio"], label + ".ratio", 0.0, False)
        down = _bounded(gear["down_ratio"], label + ".down_ratio", 0.0, True, 1.0)
        up = _bounded(gear["up_ratio"], label + ".up_ratio", 0.0, False, 1.0)
        if down >= up:
            raise PhysicsConfigError("%s: down_ratio (%g) must be below up_ratio (%g)"
                                     % (label, down, up))
        if out and ratio >= out[-1][0]:
            raise PhysicsConfigError("forward_gears ratios must decrease from gear 1 upwards "
                                     "(gear %d)" % (i + 1))
        out.append((ratio, down, up))
    # After an upshift the rpm fraction becomes up * r_next / r_this. If that is not above
    # the next gear's down threshold the box would shift straight back down (hunting).
    for i in range(len(out) - 1):
        after = out[i][2] * out[i + 1][0] / out[i][0]
        if after <= out[i + 1][1]:
            raise PhysicsConfigError(
                "gear %d -> %d hunts: after the upshift rpm/max_rpm is %.3f, not above gear %d "
                "down_ratio %.3f" % (i + 1, i + 2, after, i + 2, out[i + 1][1]))
    return out


def _check_wheel_fields(fields, name):
    if not isinstance(fields, dict):
        raise PhysicsConfigError("%s must be an object" % name)
    for field, value in fields.items():
        if str(field).startswith("_"):
            continue
        if field not in WHEEL_RULES:
            raise PhysicsConfigError("%s has unknown field %r (allowed: %s)"
                                     % (name, field, sorted(WHEEL_RULES)))
        lower, inclusive, upper = WHEEL_RULES[field]
        _bounded(value, "%s.%s" % (name, field), lower, inclusive, upper)


def validate_physics_config(physics):
    """Validate the block and return the parsed curves, gears and warnings.

    Returns {"torque_curve", "steering_curve", "forward_gears" (None when absent),
    "wheels_by_index" ({int: {...}}), "warnings" [str]}. Raises PhysicsConfigError.
    """
    result = {"torque_curve": None, "steering_curve": None, "forward_gears": None,
              "wheels_by_index": {}, "warnings": []}
    if not physics:
        return result
    if not isinstance(physics, dict):
        raise PhysicsConfigError("physics must be an object")
    unknown = sorted(k for k in physics if k not in KNOWN_KEYS and not str(k).startswith("_"))
    if unknown:
        raise PhysicsConfigError(
            "unknown physics keys %s: the loader would ignore them silently. Supported keys: %s"
            % (unknown, sorted(KNOWN_KEYS)))

    for key, (lower, inclusive) in SCALAR_RULES.items():
        if key in physics:
            _bounded(physics[key], key, lower, inclusive)
    for key in BOOL_KEYS:
        if key in physics and not isinstance(physics[key], bool):
            raise PhysicsConfigError("%s must be true or false, got %r" % (key, physics[key]))
    if "center_of_mass" in physics:
        com = physics["center_of_mass"]
        if not isinstance(com, dict) or not all(k in com for k in ("x", "y", "z")):
            raise PhysicsConfigError("center_of_mass needs x, y and z")
        for axis in ("x", "y", "z"):
            _number(com[axis], "center_of_mass." + axis)

    if "torque_curve" in physics:
        result["torque_curve"] = parse_torque_curve(physics["torque_curve"])
    if "steering_curve" in physics:
        result["steering_curve"] = parse_steering_curve(physics["steering_curve"])
    if "forward_gears" in physics:
        result["forward_gears"] = parse_forward_gears(physics["forward_gears"])

    for group in ("wheels", "front_wheels"):
        if group in physics:
            _check_wheel_fields(physics[group], group)
    by_index = physics.get("wheels_by_index", {})
    if not isinstance(by_index, dict):
        raise PhysicsConfigError("wheels_by_index must be an object keyed by wheel index")
    for key, fields in by_index.items():
        if str(key).startswith("_"):
            continue
        try:
            index = int(key)
        except (TypeError, ValueError):
            raise PhysicsConfigError("wheels_by_index key %r is not a wheel index" % (key,))
        if index < 0:
            raise PhysicsConfigError("wheels_by_index key %r must be >= 0" % (key,))
        _check_wheel_fields(fields, "wheels_by_index[%s]" % key)
        result["wheels_by_index"][index] = {k: v for k, v in fields.items()
                                            if not str(k).startswith("_")}

    curve = result["torque_curve"]
    if curve is not None and "max_rpm" in physics:
        max_rpm = float(physics["max_rpm"])
        if curve[-1][0] > max_rpm:
            result["warnings"].append(
                "torque_curve extends to %g rpm but max_rpm is %g: the points above max_rpm "
                "are never reached" % (curve[-1][0], max_rpm))
        elif curve[-1][0] < max_rpm:
            result["warnings"].append(
                "torque_curve ends at %g rpm, below max_rpm %g: behaviour between the last "
                "point and max_rpm is not documented" % (curve[-1][0], max_rpm))
    return result

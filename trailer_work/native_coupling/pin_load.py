"""Constant kingpin (fifth-wheel) vertical load on the native tractor.

The planar trailer model knows the load the kingpin puts on the tractor (`Parameters.static_loads()[2]`,
about 58 % of the trailer weight) but the native CARLA tractor only carries its own mass, so its tyres are
under-loaded (grip, braking, lateral stiffness).  This module applies that load as a held downward force at
the tractor COM plus the pitch couple that moves it to the kingpin, once per tick, before the physics step.

It is a static approximation: no load transfer under braking/acceleration, no roll, no road-slope term.
"""
import math

from .private_server import set_step
from .probe import barrier, vec

ALLOWED_KEYS = {'enabled', 'ramp_s', 'settle_s', 'max_pitch_deg', 'static_check', '_note'}


def parse_options(options):
    """Return None when disabled, else a validated dict."""
    raw = options.get('vertical_pin_load', {})
    unknown = set(raw) - ALLOWED_KEYS
    if unknown:
        raise ValueError('unknown vertical_pin_load keys: %s' % sorted(unknown))
    if not raw.get('enabled', False):
        return None
    ramp_s = float(raw.get('ramp_s', 3.0))
    settle_s = float(raw.get('settle_s', 2.0))
    max_pitch_deg = float(raw.get('max_pitch_deg', 5.0))
    if not (math.isfinite(ramp_s) and 0.0 <= ramp_s <= 30.0):
        raise ValueError('vertical_pin_load.ramp_s must be in [0, 30]')
    if not (math.isfinite(settle_s) and 0.0 <= settle_s <= 30.0):
        raise ValueError('vertical_pin_load.settle_s must be in [0, 30]')
    if not (math.isfinite(max_pitch_deg) and 0.5 <= max_pitch_deg <= 15.0):
        raise ValueError('vertical_pin_load.max_pitch_deg must be in [0.5, 15]')
    return {'ramp_s': ramp_s, 'settle_s': settle_s, 'max_pitch_deg': max_pitch_deg,
            'static_check': bool(raw.get('static_check', True))}


def hitch_load_n(parameters):
    """Downward load of the kingpin on the tractor (N), from the model's static equilibrium."""
    load = parameters.static_loads()[2]
    if not (math.isfinite(load) and 0.0 < load < 1e7):
        raise ValueError('implausible kingpin load: %r' % (load,))
    return load


def ramp_factor(elapsed_s, ramp_s):
    if ramp_s <= 0.0:
        return 1.0
    return min(1.0, max(0.0, elapsed_s / ramp_s))


def wrench(load_n, hitch_x_from_com_m, ramp, pitch_sign, raw_torque_units_per_nm, right_vector):
    """World-frame (force, torque_raw, nose_up_moment_nm) for the held pin load.

    force        : straight down at the COM (CARLA z is up).
    nose_up_moment: load * (-hitch_x); positive when the kingpin is behind the COM (the normal case).
    torque_raw   : that moment about the tractor's own lateral axis `right_vector` (world frame), scaled to
                   CARLA raw torque units; pitch_sign (+1/-1) is the measured sign that makes a positive
                   coefficient along the right axis raise the nose.
    """
    if not (math.isfinite(load_n) and load_n > 0 and 0.0 <= ramp <= 1.0):
        raise ValueError('invalid pin load or ramp')
    if pitch_sign not in (1.0, -1.0, 1, -1):
        raise ValueError('pitch sign must be +-1')
    if not (math.isfinite(raw_torque_units_per_nm) and raw_torque_units_per_nm > 0):
        raise ValueError('torque calibration is required')
    norm = math.sqrt(sum(c * c for c in right_vector))
    if not math.isclose(norm, 1.0, abs_tol=1e-3):
        raise ValueError('right vector must be a unit vector')
    force = load_n * ramp
    nose_up_nm = force * (-hitch_x_from_com_m)
    scale = pitch_sign * nose_up_nm * raw_torque_units_per_nm
    return ((0.0, 0.0, -force), tuple(scale * c for c in right_vector), nose_up_nm)


def calibrate(carla, client, world, dt, raw_torque_units_per_nm):
    """Measure, on a free gravity-less cube at the production dt, what the batch commands really do.

    Returns {'force_gain', 'pitch_sign', 'forward_z_change'}.  Raises when ApplyForce does not deliver
    F*dt over one tick (+-6 %) or when the torque produces no pitch.
    """
    bp = world.get_blueprint_library().find('static.prop.mesh')
    bp.set_attribute('mesh_path', '/Engine/BasicShapes/Cube.Cube')
    bp.set_attribute('mass', '100')
    actor = world.spawn_actor(bp, carla.Transform(carla.Location(z=80)))
    try:
        actor.set_enable_gravity(False)
        actor.set_collisions(False)
        barrier(client)
        set_step(world, dt)
        world.tick()
        mass = 100.0
        # 1. held vertical force through the batch command
        v0 = actor.get_velocity().z
        test_n = 1000.0
        responses = client.apply_batch_sync(
            [carla.command.ApplyForce(actor.id, vec(carla, (0.0, 0.0, -test_n)))], False)
        if any(r.has_error() for r in responses):
            raise RuntimeError('ApplyForce batch command failed')
        world.tick()
        v1 = actor.get_velocity().z
        force_gain = (v0 - v1) / (test_n / mass * dt)
        if not 0.94 <= force_gain <= 1.06:
            raise ValueError('ApplyForce batch gain %.3f over one %.2f s tick is outside +-6 %%' % (force_gain, dt))
        # 2. sign of a torque about the actor's right (+y) axis: does it raise the nose?
        actor.set_target_velocity(carla.Vector3D())
        actor.set_target_angular_velocity(carla.Vector3D())
        barrier(client)
        world.tick()
        fz0 = actor.get_transform().get_forward_vector().z
        # 100 N*m on a 100 kg unit cube (I ~ 16.7 kg*m^2) turns it ~0.03 rad in one 0.1 s tick: a clear,
        # unambiguous sign without wrapping.
        responses = client.apply_batch_sync(
            [carla.command.ApplyTorque(actor.id, vec(carla, (0.0, 100.0 * raw_torque_units_per_nm, 0.0)))], False)
        if any(r.has_error() for r in responses):
            raise RuntimeError('ApplyTorque batch command failed')
        world.tick()
        fz1 = actor.get_transform().get_forward_vector().z
        change = fz1 - fz0
        if not abs(change) > 1e-7:
            raise ValueError('pitch torque produced no measurable pitch (forward.z change %.3g)' % change)
        return {'force_gain': force_gain, 'pitch_sign': 1.0 if change > 0 else -1.0,
                'forward_z_change': change}
    finally:
        actor.destroy()

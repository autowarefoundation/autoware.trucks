"""Run deterministic offline examples, exporting CSV and a validation summary.

Examples use deliberately invented parameters. They are numerical demonstrations,
not measured DAF/European HGV performance or CARLA acceptance results.
"""

import argparse
from dataclasses import asdict, replace
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from planar_dynamics import Controls, Model, Parameters


SCENARIOS = ('acceleration', 'turn', 's_bend', 'brake_tractor_only', 'brake_both', 'brake_delayed')


def inputs(name, time_s, state, p):
    """Held inputs for one integration interval; no coupling to CARLA commands."""
    if name.startswith('brake_'):
        active = time_s >= 2.0-1e-10
        trailer_active = active and (name == 'brake_both' or (name == 'brake_delayed' and time_s >= 2.4-1e-10))
        return Controls(tractor_brake=0.5 if active else 0.0, trailer_brake=0.5 if trailer_active else 0.0)
    steer = 0.0
    if name == 'turn':
        steer = 0.07 if time_s >= 2.0-1e-10 else 0.0
    elif name == 's_bend' and time_s >= 2:
        steer = 0.08*math.sin(2*math.pi*(time_s-2.0)/10.0)
    elif name not in ('acceleration', 'turn', 's_bend'):
        raise ValueError(f'unknown scenario {name}')
    # Example speed controller, separate from the model. This is NOT the native
    # CARLA Ackermann controller. Fixed bounds restrict these demos to low speed.
    speed = state.tractor.longitudinal_speed_mps
    acceleration = max(-1.0, min(0.5, 0.6*(4.0-speed)))
    total_mass = p.tractor.mass_kg+p.trailer.mass_kg
    resistance = (total_mass*p.gravity_mps2*p.rolling_resistance_coefficient*math.tanh(speed/p.slip_regularization_mps)
                  + 0.5*p.air_density_kg_m3*(p.tractor.drag_area_m2+p.trailer.drag_area_m2)*speed*abs(speed))
    requested_force = total_mass*acceleration+resistance
    if requested_force >= 0:
        throttle = min(1.0, requested_force/p.max_drive_force_n) if p.max_drive_force_n > 0 else 0.0
        return Controls(steering_rad=steer, throttle=throttle)
    total_brakes = sum(a.max_brake_force_n for a in (*p.tractor.axles, *p.trailer.axles))
    brake = min(1.0, -requested_force/total_brakes) if total_brakes > 0 else 0.0
    return Controls(steering_rad=steer, tractor_brake=brake, trailer_brake=brake)


def row(model, state, command):
    e = model.evaluate(state, command)
    t, s = state.tractor, state.trailer
    data = {
        'time_s': state.time_s,
        'tractor_x_m': t.x_m, 'tractor_y_m': t.y_m, 'tractor_yaw_rad': t.yaw_rad,
        'tractor_speed_mps': t.longitudinal_speed_mps, 'tractor_vx_world_mps': t.vx_mps,
        'tractor_vy_world_mps': t.vy_mps, 'tractor_yaw_rate_radps': t.yaw_rate_radps,
        'trailer_x_m': s.x_m, 'trailer_y_m': s.y_m, 'trailer_yaw_rad': s.yaw_rad,
        'trailer_speed_mps': s.longitudinal_speed_mps, 'trailer_yaw_rate_radps': s.yaw_rate_radps,
        'articulation_rad': state.articulation_rad, 'steering_actual_rad': state.steering_rad,
        'steering_target_rad': command.steering_rad, 'throttle': command.throttle,
        'tractor_brake': command.tractor_brake, 'trailer_brake': command.trailer_brake,
        'hitch_fx_on_tractor_world_n': e.hitch_force_on_tractor_n[0],
        'hitch_fy_on_tractor_world_n': e.hitch_force_on_tractor_n[1],
        'hitch_fx_on_trailer_world_n': -e.hitch_force_on_tractor_n[0],
        'hitch_fy_on_trailer_world_n': -e.hitch_force_on_tractor_n[1],
        'hitch_force_n': math.hypot(*e.hitch_force_on_tractor_n),
        'hitch_error_m': e.hitch_position_error_m,
        'hitch_velocity_error_mps': e.hitch_velocity_error_mps,
        'hitch_acceleration_error_mps2': e.hitch_acceleration_error_mps2,
        'hitch_power_w': e.hitch_power_w, 'kinetic_energy_j': e.kinetic_energy_j,
        'tractor_ax_world_mps2': e.acceleration[0], 'tractor_ay_world_mps2': e.acceleration[1],
        'tractor_yaw_acceleration_radps2': e.acceleration[2],
        'trailer_ax_world_mps2': e.acceleration[3], 'trailer_ay_world_mps2': e.acceleration[4],
        'trailer_yaw_acceleration_radps2': e.acceleration[5],
        'max_friction_utilization': max(a.friction_utilization for a in e.axle_forces),
        'placeholder': model.parameters.placeholder,
    }
    for a in e.axle_forces:
        prefix = f'{a.body}_{a.name}'
        data.update({prefix+'_normal_load_n': a.normal_load_n,
                     prefix+'_slip_rad': a.slip_angle_rad,
                     prefix+'_fx_wheel_n': a.longitudinal_force_n,
                     prefix+'_fy_wheel_n': a.lateral_force_n})
    return data


def simulate(p, name, duration=14.0, dt=0.01, sample_period=0.05):
    for label, value in [('duration', duration), ('dt', dt), ('sample_period', sample_period)]:
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{label} must be finite and positive')
    if dt > 0.1 or sample_period < dt:
        raise ValueError('dt must be <= 0.1 s, sample_period must be >= dt')
    model = Model(p)
    state = model.initial_state(8.0 if name.startswith('brake_') else (0.0 if name == 'acceleration' else 4.0))
    rows = []
    next_sample = 0.0
    stop_time = stop_distance = None
    stop_start_x = None
    max_position_error = max_velocity_error = max_acceleration_error = max_joint_power = max_friction = max_alpha = 0.0
    peak_hitch = peak_push = peak_pull = 0.0
    while True:
        c = inputs(name, state.time_s, state, p)
        r = row(model, state, c)
        max_position_error = max(max_position_error, r['hitch_error_m'])
        max_velocity_error = max(max_velocity_error, r['hitch_velocity_error_mps'])
        max_acceleration_error = max(max_acceleration_error, r['hitch_acceleration_error_mps2'])
        max_joint_power = max(max_joint_power, abs(r['hitch_power_w']))
        max_friction = max(max_friction, r['max_friction_utilization'])
        max_alpha = max(max_alpha, abs(r['articulation_rad']))
        peak_hitch = max(peak_hitch, r['hitch_force_n'])
        # Brake examples are straight, so world Fx is also tractor longitudinal Fx.
        if state.time_s >= 2.0-1e-10 and name.startswith('brake_'):
            peak_push = max(peak_push, r['hitch_fx_on_tractor_world_n'])
            peak_pull = max(peak_pull, -r['hitch_fx_on_tractor_world_n'])
            if stop_start_x is None:
                stop_start_x = state.tractor.x_m
            if stop_time is None and abs(state.tractor.longitudinal_speed_mps) < 0.05:
                stop_time = state.time_s-2.0
                stop_distance = state.tractor.x_m-stop_start_x
        if state.time_s >= next_sample-1e-10 or state.time_s >= duration-1e-10:
            rows.append(r)
            next_sample += sample_period
        if state.time_s >= duration-1e-10:
            break
        # Align the comparison's brake events exactly even if user-selected dt
        # does not divide 2.0 or 2.4 seconds. Command changes never straddle a step.
        interval = min(dt, duration-state.time_s)
        for event in (2.0, 2.4):
            if state.time_s+1e-10 < event < state.time_s+interval-1e-10:
                interval = event-state.time_s
        state = model.step(state, c, interval)
    summary = {
        'scenario': name, 'duration_s': duration, 'control_interval_s': dt,
        'integration_max_substep_s': p.max_substep_s, 'placeholder': p.placeholder,
        'final_speed_mps': state.tractor.longitudinal_speed_mps,
        'final_tractor_position_m': [state.tractor.x_m, state.tractor.y_m],
        'peak_abs_articulation_rad': max_alpha,
        'peak_hitch_force_n': peak_hitch, 'peak_braking_push_on_tractor_n': peak_push,
        'peak_braking_pull_on_tractor_n': peak_pull,
        'max_hitch_error_m': max_position_error, 'max_hitch_velocity_error_mps': max_velocity_error,
        'max_hitch_acceleration_error_mps2': max_acceleration_error,
        'max_abs_hitch_power_w': max_joint_power, 'max_friction_utilization': max_friction,
        'stopping_time_after_brake_s': stop_time, 'stopping_distance_after_brake_m': stop_distance,
        'stopping_speed_threshold_mps': 0.05, 'csv_samples': len(rows),
        'numeric_checks_passed': (max_position_error < 1e-8 and max_velocity_error < 1e-8 and max_acceleration_error < 1e-8
                                  and max_joint_power < 1e-5 and max_friction <= 1.0+1e-10),
        'real_vehicle_validated': False,
    }
    return rows, summary


def convergence(p):
    """Held turn input, independently vary RK4 substeps, compare SI state components."""
    states = []
    for step in (0.01, 0.005, 0.0025):
        m = Model(replace(p, max_substep_s=step))
        s = m.initial_state(4)
        for _ in range(300):
            s = m.step(s, Controls(steering_rad=0.07, throttle=0.07), 0.01)
        states.append(s)
    names = ('tractor_x_m', 'tractor_y_m', 'tractor_yaw_rad', 'trailer_x_m', 'trailer_y_m',
             'trailer_yaw_rad', 'tractor_vx_mps', 'tractor_vy_mps', 'tractor_yaw_rate_radps',
             'trailer_vx_mps', 'trailer_vy_mps', 'trailer_yaw_rate_radps', 'steering_rad')
    reference = Model._pack(states[2])
    return {'reference_substep_s': 0.0025, 'duration_s': 3.0,
            'absolute_errors_by_substep': {
                str(h): dict(zip(names, [abs(a-b) for a, b in zip(Model._pack(s), reference)]))
                for h, s in zip((0.01, 0.005), states[:2])}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument('--parameters', type=Path, default=here/'placeholder_parameters.json')
    parser.add_argument('--output', type=Path, default=here/'results')
    parser.add_argument('--scenario', choices=('all', *SCENARIOS), default='all')
    parser.add_argument('--duration', type=float, default=14.0)
    parser.add_argument('--dt', type=float, default=0.01)
    parser.add_argument('--sample-period', type=float, default=0.05)
    args = parser.parse_args(argv)
    p = Parameters.load(args.parameters)
    names = SCENARIOS if args.scenario == 'all' else (args.scenario,)
    print('OFFLINE ONLY: placeholder parameters; no CARLA/ROS connection; no real-vehicle validation.')
    records = []
    args.output.mkdir(parents=True, exist_ok=True)
    for name in names:
        rows, summary = simulate(p, name, args.duration, args.dt, args.sample_period)
        if not summary['numeric_checks_passed']:
            raise ArithmeticError(f'{name}: numerical checks failed')
        path = args.output/(name+'.csv')
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        records.append(summary)
        print(f'{name}: speed={summary["final_speed_mps"]:.3f} m/s, '
              f'peak articulation={math.degrees(summary["peak_abs_articulation_rad"]):.3f} deg, '
              f'hitch error={summary["max_hitch_error_m"]:.2e} m')
    artifact = {
        'schema_version': 1, 'parameter_sha256': hashlib.sha256(args.parameters.read_bytes()).hexdigest(),
        'source_sha256': {name: hashlib.sha256((here/name).read_bytes()).hexdigest()
                          for name in ('model.py', 'run_scenarios.py')},
        'parameters': asdict(p), 'scenarios': records, 'time_step_convergence': convergence(p),
        'static_loads_n': dict(zip(('tractor_axles', 'trailer_axles', 'kingpin_downward_on_tractor'), p.static_loads())),
        'limitations': ['placeholder parameters', 'static normal loads', 'flat ground', 'no roll/pitch',
                        'axle-aggregated tires', 'no wheel speed/ABS/drivetrain', 'no collision/body contact',
                        'no native CARLA Ackermann integration', 'not validated with real vehicle data'],
    }
    (args.output/'summary.json').write_text(json.dumps(artifact, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

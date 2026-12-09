"""Load a planar-dynamics parameter file, validate it with the model's own checks and
print the derived quantities that should be compared with real-vehicle data.

Offline only: no CARLA, ROS or network. Does not modify the parameter file.
Usage: python3 -B check_parameters.py [parameters.json] [--measured-loads FILE]
The optional FILE is JSON: {"tractor_axle_loads_n": [...], "trailer_axle_loads_n": [...],
"kingpin_load_n": x}. Each value is compared with the model's static load.
"""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from planar_dynamics.model import Parameters  # noqa: E402


def pct(model, measured):
    return 100.0 * (model - measured) / measured


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('parameters', nargs='?', default=str(Path(__file__).with_name('vehicle_parameters_to_fill.json')))
    ap.add_argument('--measured-loads')
    args = ap.parse_args()
    p = Parameters.load(args.parameters)
    g = p.gravity_mps2
    t, s = p.tractor, p.trailer
    tractor_loads, trailer_loads, kingpin = p.static_loads()
    warnings = []

    print('file:', args.parameters)
    print('placeholder flag:', p.placeholder)
    if p.placeholder:
        warnings.append('placeholder=true: values are not real-vehicle data')

    print('\n-- masses and static loads (kN) --')
    print('tractor mass %.0f kg, trailer mass %.0f kg, total %.0f kg' % (t.mass_kg, s.mass_kg, t.mass_kg + s.mass_kg))
    for a, n in zip(t.axles, tractor_loads):
        print('  tractor %-8s x=%+.3f m  load %.1f kN' % (a.name, a.x_m, n / 1e3))
    for a, n in zip(s.axles, trailer_loads):
        print('  trailer %-8s x=%+.3f m  load %.1f kN' % (a.name, a.x_m, n / 1e3))
    print('  kingpin downward load on tractor %.1f kN (%.0f%% of trailer weight)'
          % (kingpin / 1e3, 100 * kingpin / (s.mass_kg * g)))
    total = sum(tractor_loads) + sum(trailer_loads)
    print('  sum of all axle loads %.1f kN vs total weight %.1f kN' % (total / 1e3, (t.mass_kg + s.mass_kg) * g / 1e3))

    if args.measured_loads:
        m = json.loads(Path(args.measured_loads).read_text(encoding='utf-8'))
        print('\n-- model static load vs measured --')
        for key, model_values in (('tractor_axle_loads_n', tractor_loads), ('trailer_axle_loads_n', trailer_loads)):
            for i, (mv, meas) in enumerate(zip(model_values, m.get(key, []))):
                print('  %s[%d]: model %.1f kN, measured %.1f kN, %+.1f%%' % (key, i, mv / 1e3, meas / 1e3, pct(mv, meas)))
                if abs(pct(mv, meas)) > 10:
                    warnings.append('%s[%d] differs from the measured load by more than 10%%' % (key, i))
        if 'kingpin_load_n' in m:
            print('  kingpin: model %.1f kN, measured %.1f kN, %+.1f%%' % (kingpin / 1e3, m['kingpin_load_n'] / 1e3, pct(kingpin, m['kingpin_load_n'])))

    front = next(a for a in t.axles if a.steered)
    rear = [a for a in t.axles if not a.steered]
    rear_mean = sum(a.x_m for a in rear) / len(rear)
    wheelbase = front.x_m - rear_mean
    print('\n-- geometry --')
    print('tractor wheelbase (front axle to rear-group mean) %.3f m' % wheelbase)
    print('kingpin position relative to rear-group mean: %+.3f m (0 = on the rear axle centre)' % (t.hitch_x_m - rear_mean))
    sx = sum(a.x_m for a in s.axles) / len(s.axles)
    print('trailer kingpin to axle-group mean %.3f m' % (s.hitch_x_m - sx))
    print('min turning radius of the tractor at the steering limit %.1f m (wheelbase/tan(max angle))'
          % (wheelbase / math.tan(p.max_steering_angle_rad)))
    print('radius of gyration: tractor %.2f m, trailer %.2f m (sqrt(I/m))'
          % (math.sqrt(t.yaw_inertia_kg_m2 / t.mass_kg), math.sqrt(s.yaw_inertia_kg_m2 / s.mass_kg)))

    print('\n-- longitudinal capability (full pedal, flat ground) --')
    total_mass = t.mass_kg + s.mass_kg
    tractor_brake = sum(a.max_brake_force_n for a in t.axles)
    trailer_brake = sum(a.max_brake_force_n for a in s.axles)
    print('drive %.0f N -> %.2f m/s2 for the combination' % (p.max_drive_force_n, p.max_drive_force_n / total_mass))
    print('brake, tractor only %.0f N, trailer only %.0f N, both -> %.2f m/s2'
          % (tractor_brake, trailer_brake, (tractor_brake + trailer_brake) / total_mass))
    drive_limit = sum(p.friction_coefficient * n for a, n in zip(t.axles, tractor_loads) if a.drive_fraction > 0)
    print('traction limit of the driven axles %.0f N (mu %.2f); drive request %.0f N'
          % (drive_limit, p.friction_coefficient, p.max_drive_force_n))
    if p.max_drive_force_n > drive_limit:
        warnings.append('max_drive_force_n exceeds the friction limit of the driven axles: wheels would saturate')
    for body, axles, loads in (('tractor', t.axles, tractor_loads), ('trailer', s.axles, trailer_loads)):
        for a, n in zip(axles, loads):
            if a.max_brake_force_n > p.friction_coefficient * n:
                warnings.append('%s axle %s: brake force %.0f N exceeds friction limit %.0f N (wheel lock-up case)'
                                % (body, a.name, a.max_brake_force_n, p.friction_coefficient * n))

    print('\n-- tyre cornering stiffness per unit load --')
    for body, axles, loads in (('tractor', t.axles, tractor_loads), ('trailer', s.axles, trailer_loads)):
        for a, n in zip(axles, loads):
            print('  %s %-8s C/N = %.2f 1/rad' % (body, a.name, a.cornering_stiffness_n_per_rad / n))

    print('\n-- warnings --')
    for w in warnings or ['none']:
        print(' *', w)


if __name__ == '__main__':
    main()

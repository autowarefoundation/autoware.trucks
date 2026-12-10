"""Physical invariants and integration checks; no server or third-party packages."""
from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from planar_dynamics import BodyState, Controls, Model, Parameters, State


def parameters():
    return Parameters.load(Path(__file__).resolve().parents[1]/'placeholder_parameters.json')


def lossless(p=None):
    p = p or parameters()
    bodies = []
    for b in (p.tractor, p.trailer):
        bodies.append(replace(b, drag_area_m2=0.0, axles=tuple(
            replace(a, cornering_stiffness_n_per_rad=0.0) for a in b.axles)))
    return replace(p, tractor=bodies[0], trailer=bodies[1], rolling_resistance_coefficient=0.0)


def run(model, state, controls, seconds, dt=0.02):
    for _ in range(round(seconds/dt)):
        state = model.step(state, controls, dt)
    return state


def momentum(p, s):
    return tuple(sum(b.mass_kg*getattr(bs, name) for b, bs in
                     [(p.tractor, s.tractor), (p.trailer, s.trailer)]) for name in ['vx_mps', 'vy_mps'])


def angular_momentum(p, s):
    return sum(b.yaw_inertia_kg_m2*bs.yaw_rate_radps
               + b.mass_kg*(bs.x_m*bs.vy_mps-bs.y_m*bs.vx_mps)
               for b, bs in [(p.tractor, s.tractor), (p.trailer, s.trailer)])


class PhysicalChecks(unittest.TestCase):
    def test_static_support_loads_preserve_total_weight_and_moments(self):
        p = parameters()
        tractor, trailer, kingpin = p.static_loads()
        g = p.gravity_mps2
        self.assertAlmostEqual(sum(tractor)+sum(trailer), (p.tractor.mass_kg+p.trailer.mass_kg)*g)
        self.assertAlmostEqual(sum(trailer)+kingpin, p.trailer.mass_kg*g)
        self.assertAlmostEqual(sum(tractor), p.tractor.mass_kg*g+kingpin)
        self.assertAlmostEqual(sum(a.x_m*n for a, n in zip(p.trailer.axles, trailer))
                               + p.trailer.hitch_x_m*kingpin, 0.0, delta=1e-8)
        self.assertAlmostEqual(sum(a.x_m*n for a, n in zip(p.tractor.axles, tractor))
                               - p.tractor.hitch_x_m*kingpin, 0.0, delta=1e-8)

    def test_payload_changes_both_tractor_and_trailer_support_loads(self):
        p = parameters()
        heavy = replace(p, trailer=replace(p.trailer, mass_kg=30000))
        self.assertGreater(heavy.static_loads()[2], p.static_loads()[2])
        self.assertGreater(sum(heavy.static_loads()[1]), sum(p.static_loads()[1]))

    def test_general_hitch_forces_torques_and_accelerations_balance(self):
        p = parameters()
        model = Model(p)
        s = model.initial_state(articulation_rad=0.2)
        bodies, offsets = [], []
        for b, bs, rate in [(p.tractor, s.tractor, 0.1), (p.trailer, s.trailer, 0.03)]:
            hx, hy = b.hitch_x_m*math.cos(bs.yaw_rad), b.hitch_x_m*math.sin(bs.yaw_rad)
            offsets.append((hx, hy))
            bodies.append(replace(bs, vx_mps=5.0+rate*hy, vy_mps=1.0-rate*hx, yaw_rate_radps=rate))
        s = State(0, *bodies, steering_rad=0.03)
        e = model.evaluate(s, Controls(throttle=0.3, trailer_brake=0.2))
        hitch_accelerations = []
        for i, (b, bs, h, sign) in enumerate(zip((p.tractor, p.trailer), bodies, offsets, (1, -1))):
            ax, ay, angular_a = e.acceleration[3*i:3*i+3]
            fx, fy, torque = e.external_generalized_force[3*i:3*i+3]
            hx_force, hy_force = (sign*v for v in e.hitch_force_on_tractor_n)
            self.assertAlmostEqual(b.mass_kg*ax, fx+hx_force, delta=1e-8)
            self.assertAlmostEqual(b.mass_kg*ay, fy+hy_force, delta=1e-8)
            self.assertAlmostEqual(b.yaw_inertia_kg_m2*angular_a,
                                   torque+h[0]*hy_force-h[1]*hx_force, delta=1e-8)
            hitch_accelerations.append((ax-angular_a*h[1]-bs.yaw_rate_radps**2*h[0],
                                        ay+angular_a*h[0]-bs.yaw_rate_radps**2*h[1]))
        for a, b in zip(*hitch_accelerations):
            self.assertAlmostEqual(a, b, places=11)
        self.assertLess(e.hitch_acceleration_error_mps2, 1e-10)

    def test_straight_acceleration_and_hitch_force_match_newton_law(self):
        p = lossless()
        m = Model(p)
        controls = Controls(throttle=0.2)
        e = m.evaluate(m.initial_state(), controls)
        force = controls.throttle*p.max_drive_force_n
        expected = force/(p.tractor.mass_kg+p.trailer.mass_kg)
        self.assertAlmostEqual(e.acceleration[0], expected, places=12)
        self.assertAlmostEqual(e.acceleration[3], expected, places=12)
        self.assertAlmostEqual(e.hitch_force_on_tractor_n[0], -p.trailer.mass_kg*expected, places=9)
        self.assertAlmostEqual(e.acceleration[1], 0.0)
        self.assertAlmostEqual(e.acceleration[2], 0.0)

    def test_acceleration_integrates_to_analytic_speed_and_position(self):
        p = lossless()
        model = Model(p)
        initial = model.initial_state()
        c = Controls(throttle=0.2)
        s = run(model, initial, c, 2.0)
        a = c.throttle*p.max_drive_force_n/(p.tractor.mass_kg+p.trailer.mass_kg)
        self.assertAlmostEqual(s.tractor.vx_mps, 2*a, places=10)
        self.assertAlmostEqual(s.tractor.x_m, 0.5*a*2**2, places=10)

    def test_heavier_trailer_reduces_acceleration_at_same_drive_force(self):
        p = lossless()
        heavy = replace(p, trailer=replace(p.trailer, mass_kg=30000))
        results = [Model(x).evaluate(Model(x).initial_state(), Controls(throttle=0.2)) for x in [p, heavy]]
        self.assertLess(results[1].acceleration[0], results[0].acceleration[0])

    def test_trailer_brake_reduces_push_and_can_pull_tractor(self):
        p = lossless()
        model = Model(p)
        state = model.initial_state(8.0)
        tractor_only = model.evaluate(state, Controls(tractor_brake=0.5))
        both = model.evaluate(state, Controls(tractor_brake=0.5, trailer_brake=0.8))
        self.assertGreater(tractor_only.hitch_force_on_tractor_n[0], 0.0)
        self.assertLess(both.hitch_force_on_tractor_n[0], tractor_only.hitch_force_on_tractor_n[0])
        trailer_only = model.evaluate(state, Controls(trailer_brake=0.8))
        self.assertLess(trailer_only.hitch_force_on_tractor_n[0], 0.0)
        self.assertLess(both.acceleration[0], tractor_only.acceleration[0])
        b1 = 0.5*sum(a.max_brake_force_n for a in p.tractor.axles)
        b2 = 0.8*sum(a.max_brake_force_n for a in p.trailer.axles)
        expected = (p.trailer.mass_kg*b1-p.tractor.mass_kg*b2)/(p.tractor.mass_kg+p.trailer.mass_kg)
        self.assertAlmostEqual(both.hitch_force_on_tractor_n[0], expected, places=7)

    def test_friction_circle_caps_every_axle(self):
        p = replace(parameters(), friction_coefficient=0.15)
        model = Model(p)
        s = model.initial_state(10.0)
        s = replace(s, tractor=replace(s.tractor, vy_mps=2.0), trailer=replace(s.trailer, vy_mps=2.0),
                    steering_rad=0.18)
        e = model.evaluate(s, Controls(throttle=1.0, tractor_brake=1.0, trailer_brake=1.0))
        for a in e.axle_forces:
            self.assertLessEqual(math.hypot(a.longitudinal_force_n, a.lateral_force_n),
                                 p.friction_coefficient*a.normal_load_n+1e-8)
            self.assertLessEqual(a.friction_utilization, 1.0+1e-12)

    def test_brake_and_lateral_forces_dissipate_energy(self):
        model = Model(parameters())
        s = model.initial_state(6.0)
        s = replace(s, tractor=replace(s.tractor, vy_mps=0.3), trailer=replace(s.trailer, vy_mps=0.3))
        c = Controls(tractor_brake=0.4, trailer_brake=0.4)
        previous = model.evaluate(s, c).kinetic_energy_j
        for _ in range(100):
            s = model.step(s, c, 0.01)
            energy = model.evaluate(s, c).kinetic_energy_j
            self.assertLessEqual(energy, previous+1e-6)
            previous = energy

    def test_rotating_unforced_system_preserves_momentum_and_energy(self):
        p = lossless()
        model = Model(p)
        s = model.initial_state(0, articulation_rad=0.3)
        # Specify one shared hitch velocity and independent yaw rates. Construct
        # consistent COM velocities directly, without using solver projection.
        bodies = []
        for b, bs, rate in [(p.tractor, s.tractor, 0.08), (p.trailer, s.trailer, -0.04)]:
            hx = b.hitch_x_m*math.cos(bs.yaw_rad)
            hy = b.hitch_x_m*math.sin(bs.yaw_rad)
            bodies.append(replace(bs, vx_mps=2.0+rate*hy, vy_mps=1.0-rate*hx, yaw_rate_radps=rate))
        s = State(0, *bodies)
        initial_p = momentum(p, s)
        initial_l = angular_momentum(p, s)
        initial_e = model.evaluate(s).kinetic_energy_j
        s = run(model, s, Controls(), 2.0)
        for got, want in zip(momentum(p, s), initial_p):
            self.assertAlmostEqual(got, want, delta=1e-5)
        self.assertAlmostEqual(angular_momentum(p, s), initial_l, delta=1e-4)
        self.assertAlmostEqual(model.evaluate(s).kinetic_energy_j, initial_e, delta=1e-5)

    def test_left_right_mirror_symmetry(self):
        model = Model(parameters())
        left = run(model, model.initial_state(4), Controls(steering_rad=0.08, throttle=0.07), 5)
        right = run(model, model.initial_state(4), Controls(steering_rad=-0.08, throttle=0.07), 5)
        for a, b in [(left.tractor, right.tractor), (left.trailer, right.trailer)]:
            self.assertAlmostEqual(a.x_m, b.x_m, places=9)
            self.assertAlmostEqual(a.y_m, -b.y_m, places=9)
            self.assertAlmostEqual(a.yaw_rad, -b.yaw_rad, places=9)
        self.assertGreater(left.tractor.yaw_rad, 0)
        self.assertGreater(left.articulation_rad, 0)

    def test_hitch_position_velocity_and_power_remain_consistent_in_turn(self):
        model = Model(parameters())
        s = model.initial_state(4)
        for _ in range(300):
            c = Controls(steering_rad=0.1*math.sin(s.time_s), throttle=0.07)
            s = model.step(s, c, 0.02)
            e = model.evaluate(s, c)
            self.assertLess(e.hitch_position_error_m, 1e-9)
            self.assertLess(e.hitch_velocity_error_mps, 1e-9)
            self.assertLess(abs(e.hitch_power_w), 1e-6)

    def test_reverse_has_dynamics_instead_of_frozen_heading(self):
        model = Model(parameters())
        s = model.initial_state(-1, articulation_rad=0.1)
        start_heading = s.trailer.yaw_rad
        s = run(model, s, Controls(throttle=-0.06), 2.0)
        self.assertLess(s.tractor.longitudinal_speed_mps, 0)
        self.assertGreater(abs(s.articulation_rad), 0.1)
        self.assertGreater(abs(s.trailer.yaw_rad-start_heading), 1e-3)

    def test_straight_emergency_braking_does_not_create_reverse_motion(self):
        model = Model(parameters())
        s = run(model, model.initial_state(4), Controls(tractor_brake=1, trailer_brake=1), 5)
        self.assertGreaterEqual(s.tractor.longitudinal_speed_mps, -1e-8)
        self.assertLess(s.tractor.longitudinal_speed_mps, 0.01)

    def test_time_step_convergence(self):
        states = []
        for h in [0.01, 0.005, 0.0025]:
            model = Model(replace(parameters(), max_substep_s=h))
            # Stay below the steering rate limiter to test smooth RK4 convergence;
            # crossing its kink legitimately reduces the observed integration order.
            states.append(run(model, model.initial_state(4), Controls(steering_rad=0.02, throttle=0.07), 3))
        def error(a, b):
            return math.sqrt(sum((x-y)**2 for x, y in zip(Model._pack(a), Model._pack(b))))
        coarse, fine = error(states[0], states[2]), error(states[1], states[2])
        self.assertLess(fine, coarse/5)
        self.assertLess(fine, 1e-5)


class InputChecks(unittest.TestCase):
    def test_invalid_numbers_and_geometry_are_rejected(self):
        p = parameters()
        for changes in [{'friction_coefficient': 0}, {'max_substep_s': 0.1},
                        {'max_drive_force_n': float('nan')}, {'placeholder': 'false'}]:
            with self.assertRaises(ValueError):
                replace(p, **changes)
        with self.assertRaises(ValueError):
            replace(p, tractor=replace(p.tractor, mass_kg=-1))
        with self.assertRaises(ValueError):
            replace(p, trailer=replace(p.trailer, hitch_x_m=-1))
        with self.assertRaises(ValueError):
            replace(p, tractor=replace(p.tractor, hitch_x_m=-100))

    def test_bad_controls_are_rejected(self):
        for changes in [{'throttle': 1.1}, {'tractor_brake': -1},
                        {'trailer_brake': float('nan')}, {'steering_rad': True}]:
            with self.assertRaises(ValueError):
                Controls(**changes)

    def test_invalid_state_and_step_are_rejected_without_mutation(self):
        model = Model(parameters())
        s = model.initial_state()
        for dt in [0, -1, float('nan'), 2]:
            with self.assertRaises(ValueError):
                model.step(s, Controls(), dt)
        with self.assertRaises(ValueError):
            model.step(replace(s, trailer=replace(s.trailer, x_m=100)), Controls(), 0.1)
        with self.assertRaises(ValueError):
            model.step(replace(s, tractor=replace(s.tractor, vx_mps=float('inf'))), Controls(), 0.1)
        self.assertEqual(s, model.initial_state())

    def test_articulation_limit_rejects_unmodelled_contact(self):
        model = Model(parameters())
        with self.assertRaises(ValueError):
            model.initial_state(articulation_rad=1.3)

    def test_steering_obeys_actuator_rate_and_angle_limits(self):
        p = parameters()
        model = Model(p)
        s = model.initial_state()
        nxt = model.step(s, Controls(steering_rad=10), 0.1)
        self.assertLessEqual(nxt.steering_rad, p.max_steering_rate_radps*0.1+1e-12)
        nxt = run(model, nxt, Controls(steering_rad=10), 2)
        self.assertLessEqual(nxt.steering_rad, p.max_steering_angle_rad+1e-10)


if __name__ == '__main__':
    unittest.main()

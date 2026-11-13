"""Reference shift schedule: table consistency, shift speeds at launch, engine speed stays on the torque curve."""
import importlib.util
import math
from pathlib import Path
import unittest

_SRC = Path(__file__).resolve().parents[1] / 'src/carla_vehicle_speed_publisher/carla_vehicle_speed_publisher/gear_schedule.py'
_spec = importlib.util.spec_from_file_location('gear_schedule', _SRC)
gs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gs)

RATIOS = {1: 5.895, 2: 4.565, 3: 3.655, 4: 2.831, 5: 2.174, 6: 1.684, 7: 1.291, 8: 1.0}
R, FD = 0.52175, 2.69


def speed_for_output_rpm(rpm):
    return rpm / FD * 2 * math.pi / 60 * R


def drive(schedule, speeds, throttle, brake=0.0, dt=0.1):
    """Gear sequence for a given speed trace."""
    return [schedule.update(dt, v, throttle, brake) for v in speeds]


class TableTests(unittest.TestCase):
    def test_hysteresis_down_below_up_at_every_throttle(self):
        for gear in range(2, 9):
            for i in range(21):
                throttle = i / 20.0
                self.assertLess(gs.down_threshold_rpm(gear, throttle), gs.up_threshold_rpm(gear - 1, throttle) + 1e-9,
                                'gear %d throttle %.2f' % (gear, throttle))

    def test_tables_are_the_reference_values(self):
        self.assertEqual(gs.up_threshold_rpm(1, 1.0), 240)
        self.assertEqual(gs.up_threshold_rpm(3, 1.0), 340)
        self.assertEqual(gs.up_threshold_rpm(5, 1.0), 580)
        self.assertEqual(gs.up_threshold_rpm(6, 1.0), 790)
        self.assertEqual(gs.up_threshold_rpm(7, 0.5), 940)
        self.assertEqual(gs.down_threshold_rpm(8, 0.3), 840)
        self.assertEqual(gs.down_threshold_rpm(7, 1.0), 700)
        self.assertAlmostEqual(gs.up_threshold_rpm(3, 0.45), 325.0)    # interpolation between 310 and 340

    def test_output_rpm(self):
        s = gs.GearSchedule()
        self.assertAlmostEqual(s.output_rpm(speed_for_output_rpm(240.0)), 240.0, places=6)
        self.assertAlmostEqual(speed_for_output_rpm(240.0), 4.87, places=2)


class ScheduleTests(unittest.TestCase):
    def test_options(self):
        self.assertIsNone(gs.GearSchedule.from_json(None))
        self.assertIsNone(gs.GearSchedule.from_json({'enabled': False}))
        self.assertIsNotNone(gs.GearSchedule.from_json({'enabled': True}))
        for bad in ({'enabled': True, 'typo': 1}, {'enabled': True, 'min_dwell_s': -1}, {'enabled': True, 'min_dwell_s': 99}):
            with self.assertRaises(ValueError):
                gs.GearSchedule.from_json(bad)

    def test_launch_holds_first_gear_until_240_rpm_and_never_shifts_early(self):
        shifts = []
        s = gs.GearSchedule(on_shift=lambda old, new, v, rpm, d: shifts.append((old, new, v, rpm)))
        speeds = [min(20.0, 0.05 + 0.25 * k) for k in range(100)]          # 2.5 m/s^2 ramp at 10 Hz
        gears = drive(s, speeds, 1.0)
        self.assertTrue(all(g == 1 for g, v in zip(gears, speeds) if v < 4.85))
        self.assertTrue(shifts, 'no shifts')
        old, new, v, rpm = shifts[0]
        self.assertEqual((old, new), (1, 2))
        self.assertGreaterEqual(rpm, 240.0)
        self.assertLess(v, 5.2)
        for (_, _, _, r) in shifts:                                         # every upshift is above its table value
            self.assertGreaterEqual(r, 240.0)
        self.assertEqual(gears[-1], 8)                                      # 20 m/s -> 985 rpm > 940: top gear

    def test_dwell_between_shifts(self):
        times = []
        t = [0.0]
        s = gs.GearSchedule(min_dwell_s=0.4, on_shift=lambda *a: times.append(t[0]))
        for k in range(120):
            t[0] = k * 0.1
            s.update(0.1, min(18.0, 0.05 + 0.4 * k), 1.0, 0.0)
        self.assertGreater(len(times), 3)
        self.assertTrue(all(b - a >= 0.4 - 1e-9 for a, b in zip(times, times[1:])))

    def test_engine_speed_stays_on_the_torque_curve_during_full_throttle_acceleration(self):
        s = gs.GearSchedule()
        v = 0.5
        for k in range(1200):
            g = s.update(0.1, v, 1.0, 0.0)
            engine_rpm = s.output_rpm(v) * RATIOS[g]
            if v > 5.2:
                self.assertTrue(600.0 <= engine_rpm <= 2400.0, 'v=%.2f gear=%d engine=%.0f rpm' % (v, g, engine_rpm))
            v = min(16.0, v + 0.1 * 1.2)
        self.assertLess(RATIOS[g], 2.0)                                     # high gear at 16 m/s, not the 1.0 ratio

    def test_braking_downshifts_and_resets_at_standstill(self):
        s = gs.GearSchedule()
        drive(s, [14.0] * 40, 1.0)                                          # settle (one shift per 0.4 s)
        cruise = s.gear
        self.assertEqual(cruise, 6)                                         # 689 rpm at the output shaft: physical gear 10
        speeds = [max(0.0, 14.0 - 0.7 * k) for k in range(40)]
        gears = drive(s, speeds, 0.0, brake=0.5)
        self.assertTrue(all(b <= a for a, b in zip(gears, gears[1:])), gears)   # monotonic downshifts
        self.assertEqual(gears[-1], 1)
        self.assertEqual(s.update(0.1, 0.0, 0.0, 0.0), 1)

    def test_standstill_with_throttle_does_not_force_first(self):
        s = gs.GearSchedule()
        drive(s, [12.0] * 40, 1.0)
        g = s.gear
        self.assertGreater(g, 1)
        after = s.update(0.1, 0.2, 0.9, 0.0)                                # low speed but driver demand: no reset to 1
        self.assertEqual(after, g - 1)                                      # one downshift per dwell, not a jump


if __name__ == '__main__':
    unittest.main()

import importlib.util, sys, types, unittest
for n in ("carla", "rclpy", "rclpy.node", "std_msgs", "std_msgs.msg"):
    sys.modules[n] = types.ModuleType(n)
sys.modules["rclpy.node"].Node = object
sys.modules["std_msgs.msg"].Float64MultiArray = object
sys.modules["std_msgs.msg"].String = object
pkg = types.ModuleType("pkg"); pkg.__path__ = []; sys.modules["pkg"] = pkg
tt = types.ModuleType("pkg.truck_telemetry"); tt.SynchronousTruckSampler = object; sys.modules["pkg.truck_telemetry"] = tt
gsm = types.ModuleType("pkg.gear_schedule"); gsm.GearSchedule = object; sys.modules["pkg.gear_schedule"] = gsm
spec = importlib.util.spec_from_file_location("pkg.sts", sys.argv.pop(1)); m = importlib.util.module_from_spec(spec)
sys.modules["pkg.sts"] = m; spec.loader.exec_module(m)


class BrakeMapTest(unittest.TestCase):
    def delivered(self, pedal):
        return m.BRAKE_DECEL_AT_MIN_MPS2 + (pedal - m.BRAKE_PEDAL_MIN) / (1 - m.BRAKE_PEDAL_MIN) * (
            m.BRAKE_DECEL_AT_FULL_MPS2 - m.BRAKE_DECEL_AT_MIN_MPS2)

    def test_request_is_delivered_between_the_two_measured_points(self):
        for request in (2.5, 3.0, 4.0, 5.0, 6.0, 6.5):
            self.assertAlmostEqual(self.delivered(m.brake_pedal_for_decel(request)), request, places=6)

    def test_pedal_floor_and_ceiling(self):
        self.assertEqual(m.brake_pedal_for_decel(0.0), m.BRAKE_PEDAL_MIN)
        self.assertEqual(m.brake_pedal_for_decel(1.0), m.BRAKE_PEDAL_MIN)
        self.assertEqual(m.brake_pedal_for_decel(50.0), 1.0)

    def test_monotonic(self):
        values = [m.brake_pedal_for_decel(a / 10.0) for a in range(0, 90)]
        self.assertEqual(values, sorted(values))

    def test_old_command_of_2_is_no_longer_a_full_pedal(self):
        self.assertLess(m.brake_pedal_for_decel(2.0), 0.2)
        self.assertGreater(m.brake_pedal_for_decel(6.0), 0.8)   # what VisionPilot's brake_mps2 = 6.0 now asks for

    def test_clamp_matches_the_measurement(self):
        self.assertLessEqual(m.MAX_DECEL_MPS2, m.BRAKE_DECEL_AT_FULL_MPS2)


if __name__ == "__main__":
    unittest.main()

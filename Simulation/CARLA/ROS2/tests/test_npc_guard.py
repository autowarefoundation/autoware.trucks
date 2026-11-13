"""Geometry and control-ownership regressions for the NPC rear-end guard."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import carla

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/carla_bridge_bringup'))
from carla_bridge_bringup.npc_following import NpcFollowingGuard, following_decision


def state(x=0.0, y=0.0, yaw=0.0, vx=0.0, vy=0.0, z=0.0):
    result = Mock()
    result.get_transform.return_value = carla.Transform(
        carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw))
    result.get_velocity.return_value = carla.Vector3D(x=vx, y=vy)
    return result


class GuardGeometryTest(unittest.TestCase):
    def setUp(self):
        self.car = carla.BoundingBox(carla.Location(z=0.8), carla.Vector3D(2.0, 0.9, 0.8))
        self.truck = carla.BoundingBox(carla.Location(x=0.2, z=1.7), carla.Vector3D(4.0, 1.45, 1.7))
        self.config = dict(NpcFollowingGuard.DEFAULTS, max_speed_mps=3.0, distance_m=12.0)

    def evaluate(self, npc, hero):
        return following_decision(npc, self.car, hero, self.truck, self.config)

    def test_actual_bumper_gap_triggers_braking_before_contact(self):
        result = self.evaluate(state(vx=3.0), state(x=14.0))
        self.assertTrue(result.brake)
        self.assertAlmostEqual(result.gap_m, 8.2, places=4)
        self.assertAlmostEqual(result.stop_gap_m, 8.5)

    def test_early_following_reduces_cap_before_emergency(self):
        result = self.evaluate(state(vx=3.0), state(x=20.0))
        self.assertFalse(result.brake)
        self.assertGreater(result.speed_cap_mps, 0.0)
        self.assertLess(result.speed_cap_mps, 3.0)

    def test_adjacent_lane_and_overpass_do_not_brake(self):
        for hero in (state(x=12.0, y=3.5), state(x=12.0, z=10.0), state(x=-10.0)):
            with self.subTest(hero=hero):
                result = self.evaluate(state(vx=3.0), hero)
                self.assertFalse(result.brake)
                self.assertEqual(result.speed_cap_mps, 3.0)

    def test_lane_straddling_and_drifting_truck_are_still_obstacles(self):
        for hero in (state(x=12.0, y=3.0, yaw=25.0), state(x=12.0, y=3.5, vy=-1.0)):
            with self.subTest(hero=hero):
                self.assertTrue(self.evaluate(state(vx=3.0), hero).brake)

    def test_rotated_world_has_same_decision(self):
        result = self.evaluate(state(yaw=90.0, vy=3.0), state(y=14.0, yaw=90.0))
        self.assertTrue(result.brake)
        self.assertAlmostEqual(result.gap_m, 8.2, places=4)


class GuardOwnershipTest(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.tm = Mock(); self.tm.get_port.return_value = 8000
        self.hero = Mock(); self.hero.id = 1
        self.hero.bounding_box = carla.BoundingBox(carla.Location(z=1.7), carla.Vector3D(4.0, 1.45, 1.7))
        self.npc = Mock(); self.npc.id = 2
        self.npc.bounding_box = carla.BoundingBox(carla.Location(z=0.8), carla.Vector3D(2.0, 0.9, 0.8))
        self.npc.get_control.return_value = carla.VehicleControl(steer=0.1)
        self.guard = NpcFollowingGuard(self.client, self.tm, self.hero,
                                       {'max_speed_mps': 3.0, 'distance_m': 12.0})
        self.guard.register(self.npc)

    def update(self, stamp, hero, speed=0.0):
        snapshot = Mock()
        snapshot.timestamp.elapsed_seconds = stamp
        snapshot.find.side_effect = lambda actor_id: hero if actor_id == 1 else state(vx=speed)
        self.guard.update(snapshot)

    def test_brake_owns_npc_control_and_requires_clearance_to_release(self):
        self.update(0.0, state(x=14.0), speed=3.0)
        self.npc.set_autopilot.assert_called_once_with(False, 8000)
        self.assertIn(2, self.guard.held)
        self.client.apply_batch_sync.assert_called_once()
        # At rest, a stopped truck closer than the requested follow gap must
        # not cause repeated handovers, even though stopping distance shrinks.
        self.update(2.0, state(x=14.0))
        self.update(4.0, state(x=14.0))
        self.assertIn(2, self.guard.held)
        self.assertEqual(self.npc.set_autopilot.call_count, 1)
        # The truck pulls away, and the release delay must actually elapse.
        self.update(5.0, state(x=22.0, vx=1.0))
        self.assertIn(2, self.guard.held)
        self.update(6.1, state(x=23.0, vx=1.0))
        self.assertNotIn(2, self.guard.held)
        self.npc.set_autopilot.assert_called_with(True, 8000)
        self.tm.distance_to_leading_vehicle.assert_called_with(self.npc, 12.0)
        self.tm.collision_detection.assert_called_with(self.npc, self.hero, True)
        self.hero.set_autopilot.assert_not_called()

    def test_missing_hero_or_failed_update_stops_only_owned_npcs(self):
        self.update(0.0, None, speed=3.0)
        self.assertIn(2, self.guard.held)
        self.guard.emergency_stop_all()
        self.npc.set_autopilot.assert_called_once_with(False, 8000)
        self.hero.set_autopilot.assert_not_called()
        with self.assertRaises(ValueError):
            self.guard.register(self.hero)


if __name__ == '__main__':
    unittest.main()

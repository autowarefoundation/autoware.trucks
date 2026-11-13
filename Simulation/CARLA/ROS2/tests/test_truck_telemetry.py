import json
from types import SimpleNamespace
import unittest

import carla
from carla_vehicle_speed_publisher.truck_telemetry import forward_clearance, collision_record, signed_radians


class RayWorld:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail
        self.obstacle_label = None
        self.obstacle_distance = 2.0

    def cast_ray(self, start, end):
        self.calls.append((start, end))
        if self.fail:
            raise RuntimeError('RPC unavailable')
        direction = (end - start) / start.distance(end)
        # A near road hit must not hide a farther wall/car hit.
        hits = [SimpleNamespace(label=carla.CityObjectLabel.Roads,
                                location=start + direction * 0.1),
                SimpleNamespace(label=carla.CityObjectLabel.NONE, location=start)]
        if self.obstacle_label is not None:
            hits.append(SimpleNamespace(label=self.obstacle_label,
                                        location=start + direction * self.obstacle_distance))
        return hits


class TruckTelemetryTest(unittest.TestCase):
    def setUp(self):
        self.box = carla.BoundingBox(carla.Location(z=1.7), carla.Vector3D(4.0, 1.45, 1.7))

    def test_clear_road_is_clear_and_rays_start_outside_body(self):
        world = RayWorld()
        self.assertEqual(forward_clearance(world, carla.Transform(), self.box), 12.0)
        self.assertEqual(len(world.calls), 10)
        self.assertTrue(all(start.x > 4.0 for start, _ in world.calls))
        self.assertGreater(max(start.y for start, _ in world.calls), self.box.extent.y)

    def test_static_wall_and_guardrail_are_detected(self):
        for label in (carla.CityObjectLabel.Walls, carla.CityObjectLabel.GuardRail):
            world = RayWorld(); world.obstacle_label = label
            self.assertAlmostEqual(forward_clearance(world, carla.Transform(), self.box), 2.0)

    def test_dynamic_vehicle_is_detected(self):
        world = RayWorld(); world.obstacle_label = carla.CityObjectLabel.Car
        world.obstacle_distance = 4.0
        self.assertAlmostEqual(forward_clearance(world, carla.Transform(), self.box), 4.0, places=5)

    def test_stale_origin_self_hit_is_excluded_by_current_body(self):
        world = RayWorld(); world.obstacle_label = carla.CityObjectLabel.Truck
        world.obstacle_distance = 0.0
        stale = carla.Transform(carla.Location(x=-0.23))
        diagnostics = {}
        # Reproduces a 0.23m old origin, inside the current truck body. Only
        # body-contained rays are removed; the outer two rays remain outside.
        def self_hits(start, end):
            return [SimpleNamespace(label=carla.CityObjectLabel.Truck, location=start)] \
                if abs(start.y) < 1.45 else []
        world.cast_ray = self_hits
        self.assertEqual(forward_clearance(world, stale, self.box,
                                          ego_transform=carla.Transform(),
                                          diagnostics=diagnostics), 12.0)
        self.assertEqual(diagnostics['self_hits'], 6)

    def test_other_truck_and_zero_distance_front_contact_are_not_filtered(self):
        for distance in (0.0, 0.05, 2.0):
            world = RayWorld(); world.obstacle_label = carla.CityObjectLabel.Truck
            world.obstacle_distance = distance
            diagnostics = {}
            self.assertAlmostEqual(forward_clearance(world, carla.Transform(), self.box,
                                                     diagnostics=diagnostics), distance, places=5)
            self.assertEqual(diagnostics['self_hits'], 0)
            self.assertEqual(diagnostics['closest_hit']['label'], 'Truck')

    def test_actual_wall_is_preserved_even_with_stale_origin(self):
        world = RayWorld(); world.obstacle_label = carla.CityObjectLabel.Walls
        world.obstacle_distance = 0.0
        self.assertEqual(forward_clearance(world, carla.Transform(carla.Location(x=-0.23)),
                                          self.box, ego_transform=carla.Transform()), 0.0)

    def test_heading_rotates_the_corridor(self):
        world = RayWorld()
        forward_clearance(world, carla.Transform(rotation=carla.Rotation(yaw=90)), self.box)
        self.assertTrue(all(end.y > start.y + 11.9 for start, end in world.calls))

    def test_rpc_failure_is_not_reported_as_clear(self):
        with self.assertRaises(RuntimeError):
            forward_clearance(RayWorld(fail=True), carla.Transform(), self.box)

    def test_rear_collision_has_actor_side_and_timestamp(self):
        actor = SimpleNamespace(id=42, type_id='vehicle.test', get_location=lambda: carla.Location(x=-6))
        event = SimpleNamespace(timestamp=10.0, other_actor=actor,
                                normal_impulse=carla.Vector3D(1, 0, 0), transform=carla.Transform())
        record = collision_record(event)
        self.assertEqual(record['side'], 'rear')
        self.assertEqual(record['other_actor_id'], 42)
        self.assertEqual(json.loads(json.dumps(record))['sim_time_s'], 10.0)

    def test_wrapped_pitch_does_not_look_like_a_rollover(self):
        self.assertAlmostEqual(signed_radians(359.9), -0.001745329251994, places=8)
        self.assertEqual(signed_radians(720.0), 0.0)


if __name__ == '__main__':
    unittest.main()

import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import carla
from carla_vehicle_speed_publisher.truck_telemetry import (
    CorridorConfig, LaneCorridor, SynchronousTruckSampler, build_lane_corridor, forward_clearance)


def straight(length=130, y=0.0):
    return [[(float(x), y) for x in range(length)]]


def arc_right(radius=80.0, length=110):
    """Centre line starting at the origin heading +x and turning right (clockwise, +y is right in CARLA)."""
    return [[(radius * math.sin(s / radius), radius * (1 - math.cos(s / radius))) for s in range(length)]]


class FakeWaypoint:
    def __init__(self, x, y, yaw=0.0, width=3.5, branches=None, step_dir=(1.0, 0.0)):
        self.transform = SimpleNamespace(location=carla.Location(x=x, y=y),
                                         rotation=carla.Rotation(yaw=yaw))
        self.lane_width = width
        self._branches = branches
        self._dir = step_dir

    def next(self, step):
        if self._branches is not None:
            return self._branches(step)
        x, y = self.transform.location.x, self.transform.location.y
        return [FakeWaypoint(x + self._dir[0] * step, y + self._dir[1] * step,
                             self.transform.rotation.yaw, self.lane_width, step_dir=self._dir)]


class FakeMap:
    def __init__(self, waypoint):
        self.waypoint = waypoint
        self.requests = []

    def get_waypoint(self, location, project_to_road=True, lane_type=None):
        self.requests.append((project_to_road, lane_type))
        return self.waypoint


class RailWorld:
    """A guardrail along the line y = rail_y (world), hit where a ray crosses it."""

    def __init__(self, rail_y, label=carla.CityObjectLabel.GuardRail):
        self.rail_y, self.label = rail_y, label

    def cast_ray(self, start, end):
        dy = end.y - start.y
        if abs(dy) < 1e-9:
            return []
        u = (self.rail_y - start.y) / dy
        if not 0.0 < u <= 1.0:
            return []
        return [SimpleNamespace(label=self.label, location=start + (end - start) * u)]


class CarWorld:
    """A parked car: every ray whose lateral position is within +-1 m of lane_y hits it at x = car_x."""

    def __init__(self, car_x, lane_y=0.0):
        self.car_x, self.lane_y = car_x, lane_y

    def cast_ray(self, start, end):
        if abs(start.y - self.lane_y) > 1.0 or end.x < self.car_x or start.x > self.car_x:
            return []
        u = (self.car_x - start.x) / (end.x - start.x)
        return [SimpleNamespace(label=carla.CityObjectLabel.Car, location=start + (end - start) * u)]


class LaneCorridorGeometryTest(unittest.TestCase):
    def test_in_lane_far_hit_counts_and_side_hit_does_not(self):
        c = LaneCorridor(straight(), close_range_m=21.0, half_width_m=2.25)
        self.assertTrue(c.accepts(60.0, 0.5, 56.0))
        self.assertTrue(c.accepts(60.0, 2.2, 56.0))
        self.assertFalse(c.accepts(60.0, 2.4, 56.0))
        self.assertFalse(c.accepts(52.0, 4.9, 48.0))      # median guardrail, 4.9 m beside the lane

    def test_close_range_hit_counts_even_when_outside_the_lane(self):
        c = LaneCorridor(straight(), close_range_m=21.0, half_width_m=2.25)
        self.assertTrue(c.accepts(18.0, 4.9, 17.0))       # truck veering towards the wall
        self.assertFalse(c.accepts(25.0, 4.9, 24.0))

    def test_curved_lane_follows_the_road_not_the_straight_extension(self):
        c = LaneCorridor(arc_right(), close_range_m=10.0, half_width_m=2.25)
        x, y = arc_right()[0][60]                          # a car 60 m along the bend (about 10 m off the straight)
        self.assertGreater(y, 8.0)
        self.assertTrue(c.accepts(x, y, 58.0))
        self.assertFalse(c.accepts(x, y - 6.0, 58.0))      # a wall on the inside of the bend
        self.assertFalse(c.accepts(x, y + 6.0, 58.0))      # outside of the bend

    def test_forks_keep_every_branch(self):
        c = LaneCorridor(straight(40) + [[(30.0, 0.0), (40.0, 5.0), (50.0, 10.0)]], 5.0, 2.25)
        self.assertTrue(c.accepts(45.0, 7.5, 40.0))
        self.assertTrue(c.accepts(35.0, 0.0, 30.0))

    def test_single_point_polyline_and_empty_input(self):
        self.assertAlmostEqual(LaneCorridor([[(0.0, 0.0)]], 1.0, 2.0).lateral_offset(3.0, 4.0), 5.0)
        self.assertEqual(LaneCorridor([], 1.0, 2.0).lateral_offset(0.0, 0.0), math.inf)
        self.assertFalse(LaneCorridor([], 1.0, 2.0).accepts(10.0, 0.0, 9.0))


class BuildCorridorTest(unittest.TestCase):
    def setUp(self):
        self.config = CorridorConfig(enabled=True)
        self.hero = carla.Transform(carla.Location(x=0.0, y=0.0), carla.Rotation(yaw=0.0))

    def test_close_range_formula_uses_the_configured_stopping_model(self):
        corridor = build_lane_corridor(FakeMap(FakeWaypoint(0.0, 0.0)), self.hero, 16.0, 100.0, self.config)
        self.assertAlmostEqual(corridor.close_range_m, 2.0 + 16.0 * 0.6 + 16.0 ** 2 / 12.0)
        corridor = build_lane_corridor(FakeMap(FakeWaypoint(0.0, 0.0)), self.hero, 11.34, 100.0, self.config)
        self.assertAlmostEqual(corridor.close_range_m, 2.0 + 11.34 * 0.6 + 11.34 ** 2 / 12.0)

    def test_centre_line_covers_the_ray_range(self):
        corridor = build_lane_corridor(FakeMap(FakeWaypoint(0.0, 0.0)), self.hero, 5.0, 100.0, self.config)
        self.assertGreaterEqual(max(x for line in corridor.polylines for x, _ in line), 100.0)

    def test_uses_driving_lanes_projected_to_the_road(self):
        road = FakeMap(FakeWaypoint(0.0, 0.0))
        build_lane_corridor(road, self.hero, 5.0, 100.0, self.config)
        self.assertEqual(road.requests, [(True, carla.LaneType.Driving)])

    def test_untrustworthy_lane_means_no_filtering(self):
        self.assertIsNone(build_lane_corridor(FakeMap(None), self.hero, 5.0, 100.0, self.config))
        off_lane = carla.Transform(carla.Location(x=0.0, y=3.0), carla.Rotation(yaw=0.0))   # 3 m from the centre line
        self.assertIsNone(build_lane_corridor(FakeMap(FakeWaypoint(0.0, 0.0)), off_lane, 5.0, 100.0, self.config))
        sideways = carla.Transform(carla.Location(), carla.Rotation(yaw=90.0))
        self.assertIsNone(build_lane_corridor(FakeMap(FakeWaypoint(0.0, 0.0)), sideways, 5.0, 100.0, self.config))
        # yaw wrap-around: -179 vs +179 is a 2 degree difference, not 358
        near_wrap = carla.Transform(carla.Location(), carla.Rotation(yaw=-179.0))
        self.assertIsNotNone(build_lane_corridor(FakeMap(FakeWaypoint(0.0, 0.0, yaw=179.0)), near_wrap, 5.0, 100.0, self.config))

    def test_fork_adds_a_second_polyline(self):
        def branches(step):
            return [FakeWaypoint(step, 0.0), FakeWaypoint(step, 4.0)]
        corridor = build_lane_corridor(FakeMap(FakeWaypoint(0.0, 0.0, branches=branches)), self.hero, 5.0, 20.0, self.config)
        self.assertEqual(len(corridor.polylines), 2)

    def test_point_budget_is_respected_on_circular_roads(self):
        config = CorridorConfig(enabled=True, max_points=50)
        def loop(step):
            return [FakeWaypoint(0.0, 0.0, branches=loop)]
        corridor = build_lane_corridor(FakeMap(FakeWaypoint(0.0, 0.0, branches=loop)), self.hero, 5.0, 10000.0, config)
        self.assertLessEqual(sum(len(line) for line in corridor.polylines), config.max_points + 3)


class ForwardClearanceWithCorridorTest(unittest.TestCase):
    def setUp(self):
        self.box = carla.BoundingBox(carla.Location(z=1.7), carla.Vector3D(4.0, 1.45, 1.7))
        self.corridor = LaneCorridor(straight(), close_range_m=21.0, half_width_m=2.25)

    def heading(self, yaw_rad):
        return carla.Transform(carla.Location(), carla.Rotation(yaw=math.degrees(yaw_rad)))

    def test_rail_grazed_at_range_is_ignored_with_the_corridor_and_counted_without(self):
        world = RailWorld(rail_y=4.9)
        transform = self.heading(0.06)                      # drifting 3.4 degrees towards the rail
        legacy = forward_clearance(world, transform, self.box, 100.0)
        self.assertTrue(40.0 < legacy < 62.0)               # the 2026-10-30 false stop (52-55 m)
        diagnostics = {}
        filtered = forward_clearance(world, transform, self.box, 100.0, diagnostics=diagnostics,
                                     corridor=self.corridor)
        self.assertEqual(filtered, 100.0)
        info = diagnostics['corridor']
        self.assertGreater(info['ignored_hits'], 0)
        self.assertAlmostEqual(info['closest_ignored']['distance_m'], legacy, places=6)
        self.assertGreater(info['closest_ignored']['lateral_m'], 2.25)
        self.assertIsNone(diagnostics['closest_hit'])

    def test_veering_hard_towards_the_rail_is_still_a_stop(self):
        world = RailWorld(rail_y=4.9)
        clearance = forward_clearance(world, self.heading(0.20), self.box, 100.0, corridor=self.corridor)
        self.assertLess(clearance, 21.0)                    # inside the unconditional close range

    def test_car_in_the_lane_counts_at_any_range(self):
        for car_x in (30.0, 60.0, 95.0):
            clearance = forward_clearance(CarWorld(car_x), carla.Transform(), self.box, 100.0,
                                          corridor=self.corridor)
            self.assertAlmostEqual(clearance, car_x - (4.0 + 0.15), places=3)

    def test_without_a_corridor_behaviour_is_unchanged(self):
        world = RailWorld(rail_y=4.9)
        transform = self.heading(0.06)
        self.assertEqual(forward_clearance(world, transform, self.box, 100.0),
                         forward_clearance(world, transform, self.box, 100.0, corridor=None))

    def test_diagnostics_are_json_serialisable(self):
        import json
        diagnostics = {}
        forward_clearance(RailWorld(4.9), self.heading(0.06), self.box, 100.0, diagnostics=diagnostics,
                          corridor=self.corridor)
        json.dumps(diagnostics)


class SamplerWithCorridorTest(unittest.TestCase):
    """End to end through SynchronousTruckSampler: map fetched once, speed read, corridor built per sample."""

    def make(self, corridor, rail_y=4.9, yaw_deg=3.4, speed=11.3):
        hero = Mock(); hero.id = 7
        hero.bounding_box = carla.BoundingBox(carla.Location(z=1.7), carla.Vector3D(4.0, 1.45, 1.7))
        world = RailWorld(rail_y)
        world.get_settings = Mock(); world.get_settings.return_value.synchronous_mode = True
        world.spawn_actor = Mock(); world.get_blueprint_library = Mock()
        snapshot = Mock(); snapshot.frame = 10; snapshot.timestamp.elapsed_seconds = 1.0
        actor = snapshot.find.return_value
        actor.get_transform.return_value = carla.Transform(carla.Location(), carla.Rotation(yaw=yaw_deg))
        actor.get_velocity.return_value = carla.Vector3D(speed, 0.0, 0.0)
        world.get_snapshot = Mock(return_value=snapshot)
        self.carla_map = FakeMap(FakeWaypoint(0.0, 0.0, yaw=yaw_deg))
        world.get_map = Mock(return_value=self.carla_map)
        return world, SynchronousTruckSampler(world, hero, distance_m=100.0, corridor=corridor)

    def test_filter_off_by_default_and_map_is_not_downloaded(self):
        world, sampler = self.make(None)
        self.addCleanup(sampler.close)
        world.get_map.assert_not_called()
        self.assertTrue(40.0 < sampler.sample(10).data[0] < 62.0)
        world2, sampler2 = self.make(CorridorConfig(enabled=False))
        self.addCleanup(sampler2.close)
        world2.get_map.assert_not_called()

    def test_filter_on_ignores_the_grazed_rail_and_downloads_the_map_once(self):
        world, sampler = self.make(CorridorConfig(enabled=True))
        self.addCleanup(sampler.close)
        for _ in range(3):
            sample = sampler.sample(10)
            self.assertEqual(sample.data[0], 100.0)
        self.assertEqual(world.get_map.call_count, 1)
        self.assertTrue(sample.diagnostics['corridor_active'])
        self.assertGreater(sample.diagnostics['corridor']['ignored_hits'], 0)
        self.assertAlmostEqual(sample.diagnostics['corridor']['close_range_m'], 2.0 + 11.3 * 0.6 + 11.3 ** 2 / 12.0, places=4)

    def test_untrustworthy_lane_falls_back_to_every_hit_counting(self):
        world, sampler = self.make(CorridorConfig(enabled=True))
        self.addCleanup(sampler.close)
        self.carla_map.waypoint = None
        sample = sampler.sample(10)
        self.assertFalse(sample.diagnostics['corridor_active'])
        self.assertTrue(40.0 < sample.data[0] < 62.0)

    def test_speed_sets_the_unconditional_close_range(self):
        world, sampler = self.make(CorridorConfig(enabled=True), yaw_deg=11.5, speed=16.0)
        self.addCleanup(sampler.close)
        self.assertLess(sampler.sample(10).data[0], 33.0)          # heading well towards the rail: counted


class CorridorConfigTest(unittest.TestCase):
    def test_absent_means_off_and_defaults_are_conservative(self):
        self.assertIsNone(CorridorConfig.from_json(None))
        self.assertFalse(CorridorConfig().enabled)
        self.assertEqual(CorridorConfig.from_json({'enabled': True}).decel_mps2, 6.0)

    def test_notes_are_ignored_but_typos_and_bad_values_are_rejected(self):
        self.assertTrue(CorridorConfig.from_json({'enabled': True, '_note': 'x'}).enabled)
        for bad in ({'enabled': True, 'half_wdth_m': 2.0}, {'enabled': 1}, {'enabled': True, 'half_width_m': 0.5},
                    {'enabled': True, 'half_width_m': 9.0}, {'enabled': True, 'decel_mps2': 0.0},
                    {'enabled': True, 'decel_mps2': float('nan')}, {'enabled': True, 'max_points': 3},
                    {'enabled': True, 'close_reaction_s': -1.0}, 'on'):
            with self.assertRaises(ValueError, msg=str(bad)):
                CorridorConfig.from_json(bad)


if __name__ == '__main__':
    unittest.main()

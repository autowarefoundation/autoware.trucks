"""Spawn on maps without spawn points: projection, direction check, ground height, validation."""
import importlib.util
import math
from pathlib import Path
import types
import unittest

_SRC = Path(__file__).resolve().parents[1] / 'src/carla_bridge_bringup/carla_bridge_bringup/spawn_selection.py'
_spec = importlib.util.spec_from_file_location('spawn_selection', _SRC)
ss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ss)


class Loc:
    def __init__(self, x=0., y=0., z=0.): self.x, self.y, self.z = x, y, z


class Rot:
    def __init__(self, pitch=0., yaw=0., roll=0.): self.pitch, self.yaw, self.roll = pitch, yaw, roll


class Tr:
    def __init__(self, location=None, rotation=None): self.location, self.rotation = location, rotation


FAKE = types.SimpleNamespace(Location=Loc, Rotation=Rot, Transform=Tr, LaneType=types.SimpleNamespace(Driving='Driving'))


class Map:
    name = 'PoV_Highway'
    def __init__(self, lane): self.lane = lane; self.calls = []
    def get_waypoint(self, loc, project_to_road=True, lane_type=None):
        self.calls.append((loc.x, loc.y, project_to_road, lane_type))
        return self.lane


def waypoint(x, y, z=0., yaw=90., pitch=0.):
    return types.SimpleNamespace(transform=Tr(Loc(x, y, z), Rot(pitch, yaw, 0.)), road_id=1, lane_id=-1, lane_width=3.85)


def world(ground=None):
    if ground is None: return types.SimpleNamespace()
    return types.SimpleNamespace(ground_projection=lambda loc, dist: types.SimpleNamespace(location=Loc(loc.x, loc.y, ground)))


SPEC = {'x': -346.59, 'y': 276.24, 'yaw_deg': 90.0}


class SpawnTests(unittest.TestCase):
    def test_uses_the_lane_centre_heading_and_ground_height(self):
        m = Map(waypoint(-346.5, 276.3, 0.0, 90.0))
        t, info = ss.resolve_spawn_transform(FAKE, world(0.2), m, SPEC)
        self.assertEqual((t.location.x, t.location.y), (-346.5, 276.3))
        self.assertAlmostEqual(t.location.z, 0.2 + 0.5)
        self.assertEqual((t.rotation.yaw, t.rotation.roll), (90.0, 0.0))
        self.assertEqual(info['z_source'], 'ground_projection')
        self.assertEqual(m.calls[0], (-346.59, 276.24, True, 'Driving'))

    def test_without_ground_projection_the_waypoint_height_is_used(self):
        t, info = ss.resolve_spawn_transform(FAKE, world(None), Map(waypoint(-346.6, 276.2, 1.5)), SPEC)
        self.assertAlmostEqual(t.location.z, 2.0); self.assertEqual(info['z_source'], 'waypoint')
        t, _ = ss.resolve_spawn_transform(FAKE, world(0.2), Map(waypoint(-346.6, 276.2, 1.5)),
                                          dict(SPEC, use_ground_projection=False))
        self.assertAlmostEqual(t.location.z, 2.0)

    def test_implausible_ground_hit_is_rejected(self):
        t, info = ss.resolve_spawn_transform(FAKE, world(12.0), Map(waypoint(-346.6, 276.2, 0.0)), SPEC)   # a bridge deck 12 m up
        self.assertAlmostEqual(t.location.z, 0.5); self.assertIn('rejected', info['z_source'])

    def test_wrong_direction_is_refused(self):
        with self.assertRaises(ValueError) as c:
            ss.resolve_spawn_transform(FAKE, world(0.), Map(waypoint(-346.6, 276.2, 0., -90.)), SPEC)
        self.assertIn('wrong carriageway', str(c.exception))
        # angles wrap: 359 vs -1 are the same direction
        ss.resolve_spawn_transform(FAKE, world(0.), Map(waypoint(-346.6, 276.2, 0., 359.)), dict(SPEC, yaw_deg=-1.0))

    def test_point_far_from_the_lane_is_refused(self):
        with self.assertRaises(ValueError):
            ss.resolve_spawn_transform(FAKE, world(0.), Map(waypoint(-340.0, 276.2)), SPEC)
        with self.assertRaises(ValueError):
            ss.resolve_spawn_transform(FAKE, world(0.), Map(None), SPEC)

    def test_validation(self):
        for bad in ({}, {'x': 1, 'y': 2}, {'x': 'a', 'y': 2, 'yaw_deg': 0}, {'x': float('nan'), 'y': 2, 'yaw_deg': 0},
                    dict(SPEC, typo=1), dict(SPEC, z_clearance_m=9), dict(SPEC, max_lane_offset_m=0),
                    dict(SPEC, max_yaw_error_deg=120), 'spawn'):
            with self.assertRaises(ValueError): ss.parse_spawn_transform(bad)
        p = ss.parse_spawn_transform(dict(SPEC, _note='ok'))
        self.assertEqual((p['z_clearance_m'], p['max_lane_offset_m'], p['max_yaw_error_deg']), (0.5, 1.5, 15.0))


if __name__ == '__main__':
    unittest.main()

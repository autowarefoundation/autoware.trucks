import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import carla

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/carla_bridge_bringup'))

SCRIPT = Path(__file__).resolve().parents[1] / 'src/carla_bridge_bringup/scripts/config_carla.py'
SPEC = importlib.util.spec_from_file_location('config_carla_test', SCRIPT)
BRIDGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BRIDGE)


class NpcFollowingTest(unittest.TestCase):
    def setUp(self):
        self.points = [carla.Transform(carla.Location(x=x)) for x in (0, 5, 25, 50)]
        blueprint = Mock(); blueprint.has_attribute.return_value = False
        library = Mock(); library.filter.return_value = [blueprint]
        self.actor = Mock()
        self.world = Mock()
        self.world.get_blueprint_library.return_value = library
        self.world.get_map.return_value.get_spawn_points.return_value = self.points
        self.world.try_spawn_actor.return_value = self.actor
        self.tm = Mock(); self.tm.get_port.return_value = 8000
        self.hero = Mock()
        self.config = {'npc_following': {'max_speed_mps': 3.0, 'distance_m': 12.0,
            'spawn_exclusion_radius_m': 20.0, 'auto_lane_change': False, 'seed': 42},
            'npc_vehicles': [{'type': 'vehicle.*', 'spawn_index': 2, 'autopilot': True}]}

    def test_low_speed_following_and_hero_detection(self):
        guard = Mock()
        actors = BRIDGE._setup_npc_traffic(self.world, self.tm, self.config, 0, self.hero, guard)
        self.assertEqual(actors, [self.actor])
        self.tm.set_desired_speed.assert_called_once_with(self.actor, 10.8)
        self.tm.distance_to_leading_vehicle.assert_called_once_with(self.actor, 12.0)
        self.tm.collision_detection.assert_called_once_with(self.actor, self.hero, True)
        self.tm.ignore_vehicles_percentage.assert_called_once_with(self.actor, 0.0)
        self.tm.auto_lane_change.assert_called_once_with(self.actor, False)
        guard.register.assert_called_once_with(self.actor)

    def test_no_npc_is_spawned_close_behind_hero(self):
        self.config['npc_vehicles'][0]['spawn_index'] = 1
        actors = BRIDGE._setup_npc_traffic(self.world, self.tm, self.config, 0, self.hero)
        self.assertEqual(actors, [])
        self.world.try_spawn_actor.assert_not_called()

    def test_random_spawn_respects_exclusion(self):
        self.config['npc_vehicles'][0].pop('spawn_index')
        BRIDGE._setup_npc_traffic(self.world, self.tm, self.config, 0, self.hero)
        spawn = self.world.try_spawn_actor.call_args.args[1]
        self.assertGreaterEqual(spawn.location.distance(self.points[0].location), 20.0)

    def test_passenger_rig_without_following_keeps_defaults(self):
        self.config.pop('npc_following')
        BRIDGE._setup_npc_traffic(self.world, self.tm, self.config, 0, self.hero)
        self.actor.set_autopilot.assert_called_once_with(True, 8000)
        self.tm.set_desired_speed.assert_not_called()
        self.tm.distance_to_leading_vehicle.assert_not_called()

    def test_manual_npc_is_not_registered_with_guard(self):
        self.config['npc_vehicles'][0]['autopilot'] = False
        guard = Mock()
        BRIDGE._setup_npc_traffic(self.world, self.tm, self.config, 0, self.hero, guard)
        guard.register.assert_not_called()


if __name__ == '__main__':
    unittest.main()

"""Verify the launch scene samples after a tick and before the next tick."""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, Mock, mock_open, patch

import rclpy
from carla_vehicle_speed_publisher import synchronous_truck_safety

SCENE = Path(os.environ.get('CARLA_SCENE_UNDER_TEST',str(
    Path(__file__).resolve().parents[3] / 'src/carla_bridge_bringup/scripts/config_carla.py')))
SPEC = importlib.util.spec_from_file_location('tick_owner_scene_test', SCENE)
scene = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(scene)


class TickOwnerSceneTest(unittest.TestCase):
    def run_scene(self, profile, distance_m=20.0, corridor_json=None, expect_corridor=None, gear_json=None):
        order = []
        frames = iter((100, 101))
        world = Mock(); vehicle = Mock(); publisher = Mock()
        client = Mock(); client.get_world.return_value = world
        def tick():
            try:
                frame = next(frames)
            except StopIteration:
                raise KeyboardInterrupt()
            order.append(('tick', frame))
            return frame
        world.tick.side_effect = tick
        publisher.publish_after_tick.side_effect = lambda frame: order.append(('sample', frame))
        args = SimpleNamespace(host='127.0.0.1', port=2100, file='fixture.json',
                               control_profile=profile, autopilot=False,traffic_manager_port=8100,
                               map_name='Town04')
        with patch.object(scene.carla, 'Client', return_value=client), \
             patch.object(scene, '_check_versions'), \
             patch.object(scene, '_setup_vehicle', return_value=vehicle), \
             patch.object(scene, '_setup_sensors', return_value=[]), \
             patch.object(scene, '_setup_npc_traffic', return_value=[]), \
             patch.object(scene, '_follow_vehicle'), \
             patch.object(scene.signal, 'signal'), patch.object(scene.time, 'sleep'), \
             patch('builtins.open', mock_open(read_data=json.dumps({'safety_ray_distance_m':distance_m,
                                                                   **({'safety_corridor': corridor_json} if corridor_json is not None else {}),
                                                                   **({'gear_schedule': gear_json} if gear_json is not None else {})}))), patch('builtins.print'), \
             patch.object(rclpy, 'init') as ros_init, \
             patch.object(rclpy, 'shutdown'), patch.object(rclpy, 'ok', return_value=True), \
             patch.object(rclpy, 'spin_once'), \
             patch.object(synchronous_truck_safety, 'SynchronousTruckSafetyPublisher',
                          return_value=publisher) as factory:
            scene.main(args)
            if profile == 'truck':
                factory.assert_called_once_with(world, vehicle, distance_m=distance_m, corridor=expect_corridor,
                                                gear_schedule=ANY)
                gear_schedule = factory.call_args.kwargs['gear_schedule']
                self.assertEqual(order, [('tick',100),('sample',100),('tick',101),('sample',101)])
                ros_init.assert_called_once()
                publisher.destroy_node.assert_called_once()
            else:
                factory.assert_not_called()
                ros_init.assert_not_called()
                self.assertEqual(order, [('tick',100),('tick',101)])
            vehicle.destroy.assert_called_once()
            return gear_schedule if profile == 'truck' else None

    def test_truck_samples_only_between_ticks_and_cleans_up(self):
        self.run_scene('truck')

    def test_passenger_does_not_enable_truck_telemetry(self):
        self.run_scene('passenger')

    def test_truck_uses_configured_ray_range_without_adding_a_tick(self):
        self.run_scene('truck',60.)

    def test_corridor_filter_is_passed_through_only_when_configured(self):
        from carla_vehicle_speed_publisher.truck_telemetry import CorridorConfig
        self.run_scene('truck', 100., {'enabled': True, 'decel_mps2': 6.0},
                       CorridorConfig(enabled=True, decel_mps2=6.0))

    def test_gear_schedule_is_passed_only_when_enabled(self):
        self.assertIsNone(self.run_scene('truck'))
        self.assertIsNone(self.run_scene('truck', gear_json={'enabled': False}))
        gear = self.run_scene('truck', gear_json={'enabled': True, 'min_dwell_s': 0.7})
        self.assertIsNotNone(gear)
        self.assertEqual(gear.min_dwell_s, 0.7)

    def test_invalid_gear_schedule_stops_the_scene_before_driving(self):
        with self.assertRaises(ValueError):
            self.run_scene('truck', gear_json={'enabled': True, 'min_dwel_s': 0.7})

    def test_invalid_corridor_configuration_stops_the_scene_before_driving(self):
        with self.assertRaises(ValueError):
            self.run_scene('truck', 100., {'enabled': True, 'half_wdth_m': 2.0})


if __name__ == '__main__':
    unittest.main()

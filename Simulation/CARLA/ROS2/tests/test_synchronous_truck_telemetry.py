import unittest
from unittest.mock import Mock

import carla

from carla_vehicle_speed_publisher.truck_telemetry import SynchronousTruckSampler


class SynchronousSamplingTest(unittest.TestCase):
    def setUp(self):
        self.hero = Mock(); self.hero.id = 7
        self.hero.bounding_box = carla.BoundingBox(
            carla.Location(z=1.7), carla.Vector3D(4.0, 1.45, 1.7))
        self.world = Mock()
        self.world.get_settings.return_value.synchronous_mode = True
        self.world.cast_ray.return_value = []
        self.snapshot = Mock(); self.snapshot.frame = 10
        self.snapshot.timestamp.elapsed_seconds = 1.0
        self.snapshot.find.return_value.get_transform.return_value = carla.Transform()
        self.world.get_snapshot.return_value = self.snapshot
        self.sampler = SynchronousTruckSampler(self.world, self.hero)

    def tearDown(self):
        self.sampler.close()

    def test_samples_frozen_frame_without_advancing_clock(self):
        sample = self.sampler.sample(10)
        self.assertEqual(sample.data[:5], [20.0, 0.0, 0.0, -1.0, 1.0])
        self.assertTrue(sample.diagnostics['frame_consistent'])
        self.assertEqual(sample.diagnostics['frame'], 10)
        self.world.tick.assert_not_called()
        self.assertEqual(self.world.cast_ray.call_count, 10)

    def test_old_snapshot_is_rejected_before_querying_rays(self):
        with self.assertRaisesRegex(RuntimeError, 'frame mismatch'):
            self.sampler.sample(11)
        self.world.cast_ray.assert_not_called()

    def test_external_tick_during_rays_is_rejected(self):
        later = Mock(); later.frame = 11
        self.world.get_snapshot.side_effect = [self.snapshot, later]
        with self.assertRaisesRegex(RuntimeError, 'advanced during rays'):
            self.sampler.sample(10)

    def test_collision_survives_a_discarded_sample(self):
        self.sampler.events.put({'sim_time_s': 0.8, 'other_actor_id': 42,
                                 'other_actor_type': 'vehicle.test', 'side': 'rear', 'impulse': 5.0})
        self.world.cast_ray.side_effect = RuntimeError('RPC failed')
        with self.assertRaises(RuntimeError):
            self.sampler.sample(10)
        self.world.cast_ray.side_effect = None
        sample = self.sampler.sample(10)
        self.assertAlmostEqual(sample.data[3], 0.2)
        self.assertEqual(sample.collisions[0]['other_actor_id'], 42)
        self.assertEqual(self.sampler.sample(10).collisions, [])

    def test_missing_hero_does_not_report_clear(self):
        self.snapshot.find.return_value = None
        with self.assertRaisesRegex(RuntimeError, 'hero missing'):
            self.sampler.sample(10)

    def test_sensor_cleanup_is_idempotent(self):
        sensor = self.sampler.sensor
        self.sampler.close(); self.sampler.close()
        sensor.stop.assert_called_once()
        sensor.destroy.assert_called_once()

    def test_asynchronous_world_cannot_start_sampler(self):
        self.world.get_settings.return_value.synchronous_mode = False
        with self.assertRaisesRegex(RuntimeError, 'synchronous tick owner'):
            SynchronousTruckSampler(self.world, self.hero)


if __name__ == '__main__':
    unittest.main()

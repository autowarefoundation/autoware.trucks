"""Check the actual safety/debug ROS topics on an isolated DDS domain."""
import json
import time
import unittest
from unittest.mock import Mock

import carla
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String

from carla_vehicle_speed_publisher.synchronous_truck_safety import SynchronousTruckSafetyPublisher


class SynchronousPublisherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init(domain_id=76)

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        world = Mock(); world.get_settings.return_value.synchronous_mode = True
        world.cast_ray.return_value = []
        hero = Mock(); hero.id = 7
        hero.bounding_box = carla.BoundingBox(carla.Location(z=1.7), carla.Vector3D(4, 1.45, 1.7))
        snapshot = Mock(); snapshot.frame = 10; snapshot.timestamp.elapsed_seconds = 1.0
        snapshot.find.return_value.get_transform.return_value = carla.Transform()
        world.get_snapshot.return_value = snapshot
        self.publisher = SynchronousTruckSafetyPublisher(world, hero)
        self.observer = Node('synchronized_safety_observer')
        self.status, self.debug, self.collisions = [], [], []
        self.subs = [
            self.observer.create_subscription(Float64MultiArray, '/vehicle/truck_safety',
                                              lambda m: self.status.append(list(m.data)), 1),
            self.observer.create_subscription(String, '/vehicle/truck_safety_debug',
                                              lambda m: self.debug.append(json.loads(m.data)), 10),
            self.observer.create_subscription(String, '/vehicle/collision_event',
                                              lambda m: self.collisions.append(json.loads(m.data)), 10)]
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.publisher); self.executor.add_node(self.observer)
        self.wait_for(lambda: self.publisher.status_pub.get_subscription_count() > 0
                      and self.publisher.debug_pub.get_subscription_count() > 0
                      and self.publisher.collision_pub.get_subscription_count() > 0)

    def wait_for(self, predicate):
        deadline = time.monotonic() + 3.0
        while not predicate():
            self.assertLess(time.monotonic(), deadline, 'ROS discovery/message timeout')
            self.executor.spin_once(timeout_sec=0.02)

    def tearDown(self):
        self.executor.shutdown()
        self.publisher.destroy_node(); self.observer.destroy_node()

    def test_frame_and_six_value_status_reach_observer(self):
        self.assertTrue(self.publisher.publish_after_tick(10))
        self.wait_for(lambda: self.status and self.debug)
        self.assertEqual(self.status[0][:5], [20.0, 0.0, 0.0, -1.0, 1.0])
        self.assertEqual(len(self.status[0]), 6)
        self.assertEqual(self.debug[0]['frame'], 10)
        self.assertTrue(self.debug[0]['frame_consistent'])

    def test_bad_frame_has_diagnostic_but_cannot_refresh_status(self):
        self.assertFalse(self.publisher.publish_after_tick(11))
        self.wait_for(lambda: self.debug)
        for _ in range(5):
            self.executor.spin_once(timeout_sec=0.01)
        self.assertEqual(self.status, [])
        self.assertFalse(self.debug[0]['frame_consistent'])

    def test_collision_event_and_age_still_reach_observer(self):
        self.publisher.sampler.events.put({'sim_time_s': 0.8, 'side': 'rear',
            'other_actor_id': 42, 'other_actor_type': 'vehicle.test', 'impulse': 5.0})
        self.publisher.publish_after_tick(10)
        self.wait_for(lambda: self.collisions and self.status)
        self.assertEqual(self.collisions[0]['other_actor_id'], 42)
        self.assertAlmostEqual(self.status[0][3], 0.2)

    def test_motion_state_uses_same_frame_and_front_bumper_origin(self):
        hero = self.publisher.hero
        actor = self.publisher.world.get_snapshot().find(hero.id)
        actor.get_velocity.return_value = carla.Vector3D(x=1.2)
        actor.get_angular_velocity.return_value = carla.Vector3D(z=5)
        hero.get_control.return_value = carla.VehicleControl(throttle=.2)
        hero.get_wheel_steer_angle.return_value = -5.0
        hero.get_physics_control.return_value.wheels = [
            carla.WheelPhysicsControl(position=carla.Vector3D(x=200,y=y)) for y in [-100,100]] + [
            carla.WheelPhysicsControl(position=carla.Vector3D(x=-200,y=y)) for y in [-100,100]]
        states=[]
        subscription=self.observer.create_subscription(Float64MultiArray,'/vehicle/truck_state',
                                                        lambda m:states.append(list(m.data)),100)
        self.subs.append(subscription)
        self.wait_for(lambda:self.publisher.state_pub.get_subscription_count()>0)
        self.publisher.publish_after_tick(10)
        self.wait_for(lambda:states)
        values=states[-1]
        self.assertEqual(len(values),13)
        self.assertEqual(values[:4],[1.0,1.0,10.0,4.0])
        self.assertAlmostEqual(values[6],1.2)
        self.assertAlmostEqual(values[9],4.0)
        self.assertAlmostEqual(values[10],6.0)


if __name__ == '__main__':
    unittest.main()

import math

import carla
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from sensor_msgs.msg import Imu

class CarlaVehicleSpeedPublisherNode(Node):
    def __init__(self):
        super().__init__('carla_vehicle_speed_publisher_node')
        self.declare_parameter('host', 'localhost')
        self.declare_parameter('port', 2000)
        self.declare_parameter('enable_truck_safety', False)
        if self.get_parameter('enable_truck_safety').value:
            raise RuntimeError('Truck safety now runs in the synchronous scene tick owner; '
                               'use the current carla_bridge launch with control_profile:=truck')
        self.imu_sub_ = self.create_subscription(Imu, '/carla/hero/imu', self.imu_callback, 1)
        self.speed_pub_ = self.create_publisher(Float64, '/vehicle/speed', 1)
        self.client = carla.Client(self.get_parameter('host').value, self.get_parameter('port').value)
        self.client.set_timeout(2.0)
        self.world = self.client.get_world()
        self.hero_actor = None
        self._try_find_hero_actor()
        self.actor_search_timer = self.create_timer(0.5, self._retry_find_hero_actor)

    def _try_find_hero_actor(self):
        for actor in self.world.get_actors().filter('vehicle.*'):
            if actor.attributes.get('role_name') == 'hero':
                self.hero_actor = actor
                return True
        return False

    def _retry_find_hero_actor(self):
        if self._try_find_hero_actor():
            self.get_logger().info(f'hero_actor found (id={self.hero_actor.id}), ready.')
            self.actor_search_timer.cancel()

    def imu_callback(self, msg):
        if self.hero_actor is None:
            return
        snapshot = self.world.get_snapshot()
        hero = snapshot.find(self.hero_actor.id)
        if hero is None:
            return
        velocity = hero.get_velocity()
        out = Float64()
        out.data = math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)
        self.speed_pub_.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = CarlaVehicleSpeedPublisherNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

import rclpy
import os
import time
import math
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from rclpy.time import Time

from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Float64, Float64MultiArray

CONTROL_PROFILES = {
    # Retains the previously implemented passenger-vehicle behavior.
    'passenger': {
        'max_acceleration': 1.5,
        'max_deceleration': 3.0,
        'preview_seconds': 2.0,
        'max_speed': None,
        'max_steering_angle': None,
        'max_steering_rate': None,
    },
    # reference-mapped heavy-truck limits: 15 degrees of road-wheel angle and the
    # supplied maximum steering rate.
    'truck': {
        'max_acceleration': 10.0,
        'max_deceleration': 2.0,
        'preview_seconds': 2.0,
        'max_speed': 16.0,
        'max_steering_angle': 0.2618,
        'max_steering_rate': 3.14,
    },
}

# CPU inference plus the visualization can take slightly longer than one second
# between complete atomic requests. Hold only the last fully validated request
# for this bounded interval; a genuine upstream loss still commands a stop.
TRUCK_COMMAND_HOLD_TIMEOUT_S = 2.0

# The synchronous tick writer is the sole actuator by default. With both
# writers active, CARLA's native Ackermann PID overwrote the tick writer's
# pedals inside the tick and produced a ~0.05 m/s limit cycle (2026-10-30 A/B).
# Set VP_TRUCK_WRITERS=both to publish the native Ackermann command again.
WRITER_MODE = os.environ.get('VP_TRUCK_WRITERS', 'direct_only')
TRACE_DIR = os.environ.get(
    'VP_CONTROL_TRACE_DIR',
    os.path.join(os.getcwd(), 'control_traces'))


class _Trace:
    """Best-effort CSV writer; a failure here must never affect control."""

    def __init__(self, tag, header):
        self.file = None
        try:
            os.makedirs(TRACE_DIR, exist_ok=True)
            path = os.path.join(TRACE_DIR, 'control_trace_%s_%d_%d.csv' % (
                tag, os.getpid(), int(time.time())))
            self.file = open(path, 'w', buffering=1)
            self.file.write(header + '\n')
        except OSError:
            self.file = None

    def row(self, *values):
        if self.file is None:
            return
        try:
            self.file.write(','.join(str(v) for v in values) + '\n')
        except (OSError, ValueError):
            self.file = None


class CarlaControlPublisher(Node):
    def __init__(self):
        super().__init__('carla_control_publisher')
        self.declare_parameter('control_profile', 'passenger')
        profile_name = self.get_parameter('control_profile').value
        if profile_name not in CONTROL_PROFILES:
            raise ValueError(
                "Unknown control_profile '{}'; choose one of {}".format(
                    profile_name, sorted(CONTROL_PROFILES)
                )
            )
        self.control_profile = CONTROL_PROFILES[profile_name]
        self.get_logger().info(
            "Control profile '{}': accel=[-{},+{}] m/s², preview={}s, max_speed={}, "
            "steer_limit={}, steer_rate={} (input left-positive; CARLA right-positive)".format(
                profile_name,
                self.control_profile['max_deceleration'],
                self.control_profile['max_acceleration'],
                self.control_profile['preview_seconds'],
                self.control_profile['max_speed'],
                self.control_profile['max_steering_angle'],
                self.control_profile['max_steering_rate'],
            )
        )
        self.steering_sub_ = self.create_subscription(Float64, '/vehicle/steering_cmd', self.steering_callback, 1)
        self.throttle_sub_ = self.create_subscription(Float64, '/vehicle/throttle_cmd', self.throttle_callback, 1)
        self.speed_sub_ = self.create_subscription(Float64, '/vehicle/speed', self.speed_callback, 1)
        self.ackerman_control_pub_ = self.create_publisher(AckermannDriveStamped, "/carla/hero/ackermann_control_cmd", 1)

        self.speed = 0.0
        self.speed_cap = self.control_profile['max_speed']
        self.atomic_active = False
        self.last_atomic_stamp = -1.0
        self.last_atomic_wall = -1.0
        self.last_sequence = -1.0
        self.last_control_log = -1.0
        self.trace = _Trace(
            'ackermann',
            'wall_s,writer,reason,sequence,stamp_s,stamp_source,target_speed,'
            'accel_limit,steer_cmd,actual_speed,published')
        self.get_logger().info('Truck writer mode: %s' % WRITER_MODE)
        if profile_name == 'truck':
            self.speed_cap_sub = self.create_subscription(
                Float64, '/vehicle/speed_cap_cmd', self.speed_cap_callback, 1)
            self.atomic_sub = self.create_subscription(
                Float64MultiArray, '/vehicle/truck_control_cmd', self.atomic_callback, 1)
        self.v_ref = 30.0
        self.steering_angle_cmd = 0.0
        self.acceleration = 0.0
        self.last_published_steering = 0.0
        self.last_publish_wall = None

        # Publish only once BOTH a fresh steering and a fresh throttle have
        # arrived. Each planning cycle in VisionPilot emits one steering + one
        # throttle together, so this fires once per cycle, at the planner's own
        # rate, with no zero-order-hold delay.
        self.have_steering = False
        self.have_throttle = False

        # Failsafe watchdog: if upstream stalls, don't keep applying the last
        # (possibly full-lock) command forever. See note below.
        self.last_cmd_wall = time.monotonic()
        self.watchdog_active = False
        if profile_name == 'truck':
            self.watchdog = self.create_timer(
                0.2, self.watchdog_callback, clock=Clock(clock_type=ClockType.STEADY_TIME))


    def publish_control(self):
        now = self.get_clock().now()
        wall = time.monotonic()
        acceleration = min(
            self.control_profile['max_acceleration'],
            max(-self.control_profile['max_deceleration'], self.acceleration)
        )
        v = max(0.0, self.speed + acceleration * self.control_profile['preview_seconds'])
        max_speed = self.control_profile['max_speed']
        if max_speed is not None:
            v = min(max_speed, v)
        if self.speed_cap is not None:
            v = min(self.speed_cap, v)
            if self.speed_cap == 0.0:
                acceleration = -self.control_profile['max_deceleration']

        steering = float(self.steering_angle_cmd)
        max_steering_angle = self.control_profile['max_steering_angle']
        if max_steering_angle is not None:
            steering = min(max_steering_angle, max(-max_steering_angle, steering))

        max_steering_rate = self.control_profile['max_steering_rate']
        if max_steering_rate is not None and self.last_publish_wall is not None:
            # Native CARLA publishes /clock with an incompatible QoS in this
            # deployment, leaving the ROS clock at zero.  Steering-rate
            # limiting must therefore use a clock that always advances.
            dt = wall - self.last_publish_wall
            # Bound the interval so a paused simulation cannot permit a large
            # one-step steering jump when it resumes.
            max_delta = max_steering_rate * min(0.5, max(0.0, dt))
            steering = min(
                self.last_published_steering + max_delta,
                max(self.last_published_steering - max_delta, steering)
            )

        cmd = AckermannDriveStamped()
        # CARLA's native Ackermann subscriber discards an all-zero source
        # timestamp.  When the node has no usable /clock sample, the atomic
        # command's image stamp is the authoritative CARLA simulation time.
        # Preserve normal ROS time whenever it is available.
        stamp_source = 'zero'
        if now.nanoseconds > 0:
            cmd.header.stamp = now.to_msg()
            stamp_source = 'ros_clock'
        elif self.atomic_active and self.last_atomic_stamp >= 0.0:
            cmd.header.stamp = Time(
                nanoseconds=round(self.last_atomic_stamp * 1e9)
            ).to_msg()
            stamp_source = 'atomic_fallback'
        cmd.header.frame_id = 'hero'
        # Vision Pilot uses ROS/vehicle-frame left-positive road-wheel angles.
        # CARLA 0.9.16 native ROS 2 forwards Ackermann angles unchanged to its
        # right-positive actuator. Convert once, after limiting in input space.
        cmd.drive.steering_angle = -steering
        cmd.drive.steering_angle_velocity = max_steering_rate or 0.0
        cmd.drive.speed = v
        if self.control_profile['max_speed'] is not None:
            # Native Ackermann treats this field as an unsigned acceleration
            # limit, and ZERO removes the limit. Braking follows target speed.
            braking = acceleration < -0.01 or self.speed > v + 0.05
            cmd.drive.acceleration = (self.control_profile['max_deceleration'] if braking
                                      else self.control_profile['max_acceleration'])
        else:
            cmd.drive.acceleration = acceleration
        cmd.drive.jerk = 10.0
        publish = WRITER_MODE != 'direct_only'
        if publish:
            self.ackerman_control_pub_.publish(cmd)
        self.trace.row(
            '%.4f' % time.time(), 'ackermann', 'command', int(self.last_sequence),
            '%.4f' % (cmd.header.stamp.sec + cmd.header.stamp.nanosec * 1e-9),
            stamp_source, '%.4f' % v, '%.2f' % cmd.drive.acceleration,
            '%.5f' % steering, '%.4f' % self.speed, int(publish))
        self.last_published_steering = steering
        self.last_publish_wall = wall

        self.last_cmd_wall = time.monotonic()
        self.watchdog_active = False

        if self.atomic_active and wall-self.last_control_log >= 1.0:
            source_age = (now.nanoseconds * 1e-9 - self.last_atomic_stamp
                          if now.nanoseconds > 0 else wall-self.last_atomic_wall)
            self.get_logger().info(f'[TruckControl] source_age={source_age:.3f}s '
                f'steer_left={steering:.4f}rad target={v:.3f}m/s actual={self.speed:.3f}m/s '
                f'accel_limit={cmd.drive.acceleration:.2f}m/s2')
            self.last_control_log = wall

    def atomic_callback(self, msg):
        # v1: schema, sequence, image simulation stamp, left-positive wheel
        # angle, signed desired acceleration, speed cap. Apply as one command.
        data = msg.data
        if len(data) != 6 or data[0] != 1.0 or not all(math.isfinite(v) for v in data):
            self.get_logger().error('Invalid atomic truck command')
            return
        _, sequence, stamp, steering, acceleration, cap = data
        now = self.get_clock().now().nanoseconds*1e-9
        # CARLA native ROS can publish camera/vehicle messages before a usable
        # /clock sample reaches this node.  In that bootstrap state ROS time is
        # exactly zero while VisionPilot's image stamp is already CARLA time;
        # comparing the two would reject every command as "from the future" and
        # leave the vehicle held by the watchdog.  Sequence monotonicity plus
        # the steady-clock watchdog still prevent replay/stale commands.  Once
        # simulated time is available, retain the tight source-time window.
        clock_ready = now > 0.0
        if (cap < 0.0 or stamp < 0.0 or stamp <= self.last_atomic_stamp
                or (clock_ready and (now-stamp > 1.2 or stamp-now > 0.2))):
            return
        self.atomic_active = True
        self.last_sequence = sequence
        self.last_atomic_stamp = stamp
        self.last_atomic_wall = time.monotonic()
        self.steering_angle_cmd, self.acceleration = steering, acceleration
        self.speed_cap = min(self.control_profile['max_speed'], cap)
        self.have_steering = self.have_throttle = False
        self.publish_control()

    def try_publish(self):
        if self.have_steering and self.have_throttle:
            self.publish_control()
            self.have_steering = False
            self.have_throttle = False

    def steering_callback(self, msg):
        if self.atomic_active and time.monotonic()-self.last_atomic_wall < 2.0:
            return
        # self.get_logger().info(f'Steering command received: {msg.data}')
        self.steering_angle_cmd = msg.data
        self.have_steering = True
        self.try_publish()

    def throttle_callback(self, msg):
        if self.atomic_active and time.monotonic()-self.last_atomic_wall < 2.0:
            return
        # self.get_logger().info(f'Throttle command received: {msg.data}')
        self.acceleration = msg.data
        self.have_throttle = True
        self.try_publish()

    def speed_callback(self, msg):
        self.speed = msg.data

    def speed_cap_callback(self, msg):
        if self.atomic_active and time.monotonic()-self.last_atomic_wall < 2.0:
            return
        self.speed_cap = min(self.control_profile['max_speed'], max(0.0, msg.data)) \
            if math.isfinite(msg.data) else 0.0

    def watchdog_callback(self):
        dt = time.monotonic() - self.last_cmd_wall
        if dt > TRUCK_COMMAND_HOLD_TIMEOUT_S:
            msg = AckermannDriveStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'hero'
            msg.drive.steering_angle = -self.last_published_steering
            msg.drive.speed = 0.0
            msg.drive.acceleration = self.control_profile['max_deceleration']
            publish = WRITER_MODE != 'direct_only'
            if publish:
                self.ackerman_control_pub_.publish(msg)
            self.trace.row(
                '%.4f' % time.time(), 'ackermann', 'watchdog', int(self.last_sequence),
                '%.4f' % (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9),
                'ros_clock', '0.0000', '%.2f' % msg.drive.acceleration,
                '%.5f' % (-msg.drive.steering_angle), '%.4f' % self.speed, int(publish))
            self.have_steering = self.have_throttle = False
            if not self.watchdog_active:
                self.get_logger().warn(
                    f'Watchdog: no complete command for {dt:.2f}s '
                    f'(limit {TRUCK_COMMAND_HOLD_TIMEOUT_S:.1f}s); stopping')
            self.watchdog_active = True


def main(args=None):
    rclpy.init(args=args)
    node = CarlaControlPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

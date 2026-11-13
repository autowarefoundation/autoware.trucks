"""ROS publisher called by the CARLA scene's synchronous tick owner."""
import json
import math
import os
import time

import carla

from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String

from .gear_schedule import GearSchedule
from .truck_telemetry import SynchronousTruckSampler

TRUCK_COMMAND_HOLD_TIMEOUT_S = 2.0
# Matches the planner's own acceleration ceiling (longitudinal_planning.hpp a=1.5);
# the former 0.3 m/s2 clamp is removed. Throttle limit scales with it: with the
# unchanged 0.2 gain, a 1.5 m/s2 request (3 m/s preview error) gives 0.6.
MAX_ACCEL_MPS2 = 10.0
MAX_SPEED_MPS = 16.0
MAX_THROTTLE = 1.0
# Brake pedal <-> deceleration, measured on this rig (dry road, 29 t, steady frames above 3 m/s):
#   pedal 0.15 -> ~2.4 m/s^2   pedal 1.0 -> ~6.8 m/s^2   (nothing in between has been measured).
# The two points are joined linearly; replace them when mid-range pedals are measured.
BRAKE_PEDAL_MIN = 0.15
BRAKE_DECEL_AT_MIN_MPS2 = 2.4
BRAKE_DECEL_AT_FULL_MPS2 = 6.8
# Largest deceleration a command may ask for (the full-pedal measurement, rounded down).
MAX_DECEL_MPS2 = 6.5


def brake_pedal_for_decel(decel_mps2):
    """Pedal [0.15, 1] that delivers decel_mps2; the pedal floor already gives ~2.4 m/s^2."""
    if decel_mps2 <= BRAKE_DECEL_AT_MIN_MPS2:
        return BRAKE_PEDAL_MIN
    fraction = (decel_mps2 - BRAKE_DECEL_AT_MIN_MPS2) / (BRAKE_DECEL_AT_FULL_MPS2 - BRAKE_DECEL_AT_MIN_MPS2)
    return min(1.0, BRAKE_PEDAL_MIN + (1.0 - BRAKE_PEDAL_MIN) * fraction)
TRACE_DIR = os.environ.get(
    'VP_CONTROL_TRACE_DIR',
    os.path.join(os.getcwd(), 'control_traces'))


class SynchronousTruckSafetyPublisher(Node):
    def __init__(self, world, hero, distance_m=20.0, corridor=None, gear_schedule=None):
        super().__init__('carla_synchronous_truck_safety')
        self.status_pub = self.create_publisher(Float64MultiArray, '/vehicle/truck_safety', 1)
        self.collision_pub = self.create_publisher(String, '/vehicle/collision_event', 10)
        self.debug_pub = self.create_publisher(String, '/vehicle/truck_safety_debug', 10)
        self.state_pub = self.create_publisher(Float64MultiArray, '/vehicle/truck_state', 100)
        self.world, self.hero = world, hero
        self.geometry = None
        self.sampler = SynchronousTruckSampler(world, hero, distance_m=distance_m, corridor=corridor)
        self.last_corridor_log = -1.0
        self.gear_schedule = gear_schedule
        if gear_schedule is not None:
            gear_schedule.on_shift = self._log_shift
            self.get_logger().info('Reference gear schedule ON (min dwell %.2f s); CARLA autobox bypassed' % gear_schedule.min_dwell_s)
        if corridor is not None and corridor.enabled:
            self.get_logger().info('Truck ray corridor filter ON: %s' % (corridor,))
        self.last_warning = -1.0
        # CARLA 0.9.16's native ROS 2 Ackermann subscriber is observable on
        # DDS but does not actuate this synchronous truck scene. Keep the
        # Ackermann topic for observability, but execute the same atomic
        # VisionPilot command here, immediately before the sole world.tick().
        self.atomic_sub = self.create_subscription(
            Float64MultiArray, '/vehicle/truck_control_cmd', self._atomic_callback, 1)
        self.last_sequence = -1.0
        self.last_stamp = -1.0
        self.command = None
        self.command_wall = -math.inf
        self.last_steer_rad = 0.0
        self.pending_trace = None
        self.trace_file = None
        try:
            os.makedirs(TRACE_DIR, exist_ok=True)
            path = os.path.join(TRACE_DIR, 'control_trace_direct_%d_%d.csv' % (
                os.getpid(), int(time.time())))
            self.trace_file = open(path, 'w', buffering=1)
            self.trace_file.write(
                'wall_s,frame,writer,branch,sequence,cmd_age_s,speed_pre,target_speed,'
                'wrote_throttle,wrote_brake,pre_write_throttle,pre_write_brake,pre_write_gear,'
                'post_write_throttle,post_write_brake,post_write_gear,'
                'post_tick_throttle,post_tick_brake,post_tick_gear\n')
        except OSError:
            self.trace_file = None
        self.get_logger().info('Truck safety: synchronized with tick owner; self filtering enabled')

    def _log_shift(self, old, new, speed_mps, output_rpm, throttle):
        self.get_logger().info('[GearSchedule] %d->%d v=%.2f m/s output=%.0f rpm throttle=%.2f'
                               % (old, new, speed_mps, output_rpm, throttle))

    def _forward_speed(self):
        velocity = self.hero.get_velocity()
        forward = self.hero.get_transform().get_forward_vector()
        return velocity.x * forward.x + velocity.y * forward.y + velocity.z * forward.z

    def _select_gear(self, control, dt_s, speed):
        """Reference shift table on the output-shaft speed, sent as a manual gear (the autobox shifts on engine speed)."""
        if self.gear_schedule is None:
            return
        control.manual_gear_shift = True
        control.gear = self.gear_schedule.update(dt_s, speed, control.throttle, control.brake)

    def _read_control(self):
        try:
            c = self.hero.get_control()
            return '%.4f' % c.throttle, '%.4f' % c.brake, c.gear
        except (RuntimeError, AttributeError):
            return 'err', 'err', 'err'

    def _flush_trace(self, frame):
        record, self.pending_trace = self.pending_trace, None
        if record is None or self.trace_file is None:
            return
        post = self._read_control()
        try:
            self.trace_file.write(','.join(str(v) for v in
                                           (record[0], frame, 'direct') + record[1:] + post) + '\n')
        except (OSError, ValueError):
            self.trace_file = None

    def _atomic_callback(self, message):
        data = message.data
        if len(data) != 6 or data[0] != 1.0 or not all(math.isfinite(value) for value in data):
            self.get_logger().error('Ignoring malformed atomic truck command')
            return
        _, sequence, stamp, steering, acceleration, speed_cap = data
        # Replay guard uses the image simulation stamp, which stays monotonic
        # when VisionPilot restarts and its sequence counter starts over.
        if stamp <= self.last_stamp or stamp < 0.0 or speed_cap < 0.0:
            return
        self.last_sequence = sequence
        self.last_stamp = stamp
        self.command = (steering, acceleration, speed_cap)
        self.command_wall = time.monotonic()

    def apply_control_before_tick(self, dt_s):
        """Apply a validated request for a bounded time in the sole tick owner."""
        stale = time.monotonic() - self.command_wall > TRUCK_COMMAND_HOLD_TIMEOUT_S
        # Gear: with a gear_schedule the reference shift table picks it (manual_gear_shift); without one,
        # CARLA's autobox (use_gear_autobox + forward_gears) selects the gear.
        control = carla.VehicleControl()
        pre_write = self._read_control()
        wall = time.time()
        age = time.monotonic() - self.command_wall
        if stale or self.command is None:
            control.brake = 1.0
            self._select_gear(control, dt_s, self._forward_speed())
            self.hero.apply_control(control)
            self.pending_trace = (
                '%.4f' % wall, 'stale' if self.command is not None else 'nocmd',
                int(self.last_sequence), '%.3f' % age, '', '', '%.4f' % control.throttle,
                '%.4f' % control.brake) + pre_write + self._read_control()
            return

        steering, requested_accel, requested_cap = self.command
        max_accel, max_decel, max_speed = MAX_ACCEL_MPS2, MAX_DECEL_MPS2, MAX_SPEED_MPS
        max_steer, max_steer_rate = 0.2618, 3.14
        acceleration = min(max_accel, max(-max_decel, requested_accel))
        cap = min(max_speed, requested_cap)
        velocity = self.hero.get_velocity()
        forward = self.hero.get_transform().get_forward_vector()
        speed = velocity.x * forward.x + velocity.y * forward.y + velocity.z * forward.z
        target_speed = min(cap, max(0.0, speed + max(0.0, acceleration) * 2.0))

        desired_steer = min(max_steer, max(-max_steer, steering))
        step = max_steer_rate * max(0.0, min(0.5, dt_s))
        steer = min(self.last_steer_rad + step, max(self.last_steer_rad - step, desired_steer))
        self.last_steer_rad = steer
        # The 0.20 direct-pedal probe produced roughly 0.35 m/s after 0.8 s
        # in this exact rig. This velocity-error gain stays below that probe
        # while the target/cap feedback prevents speed runaway.
        speed_error = target_speed - speed
        branch = 'coast'
        if acceleration < -0.01 or speed > cap + 0.05:
            control.brake = brake_pedal_for_decel(max(0.0, -acceleration))
            branch = 'brake'
        elif speed_error > 0.0:
            control.throttle = min(MAX_THROTTLE, 0.2 * speed_error)
            branch = 'throttle'
        control.steer = -steer / max_steer
        self._select_gear(control, dt_s, speed)
        self.hero.apply_control(control)
        self.pending_trace = (
            '%.4f' % wall, branch, int(self.last_sequence), '%.3f' % age,
            '%.4f' % speed, '%.4f' % target_speed, '%.4f' % control.throttle,
            '%.4f' % control.brake) + pre_write + self._read_control()

    def publish_after_tick(self, frame):
        self._flush_trace(frame)
        try:
            sample = self.sampler.sample(frame)
        except (RuntimeError, ValueError) as error:
            # Preserve stale-data protection. A failed query cannot refresh a
            # previously clear status, or turn an unknown distance into zero.
            debug = String()
            debug.data = json.dumps({'frame': frame, 'frame_consistent': False,
                                     'error': str(error)})
            self.debug_pub.publish(debug)
            if time.monotonic() - self.last_warning >= 1.0:
                self.get_logger().error('Truck telemetry unavailable: ' + str(error))
                self.last_warning = time.monotonic()
            return False
        for record in sample.collisions:
            event = String()
            event.data = json.dumps(record)
            self.collision_pub.publish(event)
            self.get_logger().warn('Collision: ' + event.data)
        status = Float64MultiArray()
        status.data = sample.data
        self.status_pub.publish(status)
        self.publish_vehicle_state(frame)
        debug = String()
        debug.data = json.dumps(sample.diagnostics)
        self.debug_pub.publish(debug)
        corridor_info = sample.diagnostics.get('corridor')
        if corridor_info and corridor_info['ignored_hits'] \
                and time.monotonic() - self.last_corridor_log >= 5.0:
            self.get_logger().info('[TruckCorridor] ' + json.dumps(corridor_info))
            self.last_corridor_log = time.monotonic()
        if sample.data[0] < 4.0 or sample.diagnostics['self_hits']:
            if time.monotonic() - self.last_warning >= 1.0:
                self.get_logger().info('[TruckRay] ' + debug.data)
                self.last_warning = time.monotonic()
        return True

    def publish_vehicle_state(self, frame):
        """Publish bumper pose and actuator feedback from this frozen physics frame."""
        try:
            snapshot = self.world.get_snapshot()
            if snapshot.frame != frame:
                return
            actor = snapshot.find(self.hero.id)
            transform = actor.get_transform()
            forward = transform.get_forward_vector()
            box = self.hero.bounding_box
            bumper_x = box.location.x + box.extent.x
            bumper = transform.transform(carla.Location(x=bumper_x, y=box.location.y))
            if self.geometry is None:
                try:
                    self.geometry = self.measure_geometry(transform, bumper_x)
                except (AttributeError, TypeError, RuntimeError, ValueError):
                    self.geometry = (5.8, 6.8)
                    self.get_logger().warn('Using truck geometry approximation 5.8/6.8m')
            wheelbase, rear_offset = self.geometry
            velocity = actor.get_velocity()
            angular = actor.get_angular_velocity()
            control = self.hero.get_control()
            try:
                steer = -math.radians(self.hero.get_wheel_steer_angle(carla.VehicleWheelLocation.FL_Wheel)
                                     + self.hero.get_wheel_steer_angle(carla.VehicleWheelLocation.FR_Wheel)) / 2.0
            except (AttributeError, TypeError, RuntimeError):
                steer = -float(control.steer)*math.radians(25.0)
            message = Float64MultiArray()
            message.data = [1.0, float(snapshot.timestamp.elapsed_seconds), float(frame),
                float(bumper.x), -float(bumper.y), -math.radians(transform.rotation.yaw),
                float(velocity.x*forward.x + velocity.y*forward.y + velocity.z*forward.z),
                -math.radians(angular.z), float(steer), float(wheelbase), float(rear_offset),
                float(control.throttle), float(control.brake)]
            self.state_pub.publish(message)
        except (AttributeError, TypeError, RuntimeError, ValueError) as error:
            if time.monotonic() - self.last_warning >= 1.0:
                self.get_logger().warn('Truck motion state unavailable: ' + str(error))
                self.last_warning = time.monotonic()

    def measure_geometry(self, transform, bumper_x):
        # CARLA 0.9.16 exposes UE wheel locations in world centimetres. Verify
        # transformed positions against the vehicle bounds before using them.
        wheels = self.hero.get_physics_control().wheels
        inverse = transform.get_inverse_matrix()
        local = []
        for wheel in wheels:
            p = wheel.position
            xyz = [float(p.x)/100.0, float(p.y)/100.0, float(p.z)/100.0, 1.0]
            local.append([sum(inverse[row][col]*xyz[col] for col in range(4)) for row in range(3)])
        if len(local) >= 4:
            front = sum(p[0] for p in local[:2])/2
            rear = sum(p[0] for p in local[2:])/len(local[2:])
            wheelbase, rear_offset = front-rear, bumper_x-rear
            if (2.0 <= wheelbase <= 10.0 and 2.0 <= rear_offset <= 12.0
                    and all(abs(p[1]) < 2.5 and abs(p[0]) < 8 for p in local)):
                self.get_logger().info(f'Truck geometry: measured wheelbase={wheelbase:.3f}m '
                                       f'bumper_to_rear_axle={rear_offset:.3f}m')
                return wheelbase, rear_offset
        self.get_logger().warn('Wheel geometry unavailable; using configured truck approximation 5.8/6.8m')
        return 5.8, 6.8

    def destroy_node(self):
        self.sampler.close()
        return super().destroy_node()

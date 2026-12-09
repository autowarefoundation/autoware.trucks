# CARLA control publisher

The node converts Vision Pilot control requests to CARLA 0.9.16 native ROS 2 Ackermann targets.
The current truck path uses one atomic command; scalar topics remain for compatibility.

| Topic | Type | Role |
| --- | --- | --- |
| `/vehicle/truck_control_cmd` | `std_msgs/msg/Float64MultiArray` | Current truck request: schema, sequence, image simulation time, left-positive wheel angle, signed desired acceleration, speed cap |
| `/vehicle/speed` | `std_msgs/msg/Float64` | Measured ego speed |
| `/carla/hero/ackermann_control_cmd` | `ackermann_msgs/msg/AckermannDriveStamped` | Output to the native CARLA controller, right-positive steering |
| `/vehicle/steering_cmd` | `std_msgs/msg/Float64` | Legacy left-positive wheel angle in radians |
| `/vehicle/throttle_cmd` | `std_msgs/msg/Float64` | Legacy signed desired acceleration in m/s², despite the topic name |
| `/vehicle/speed_cap_cmd` | `std_msgs/msg/Float64` | Legacy speed-cap input |

The atomic payload has six values:

```text
[1, sequence, source_image_stamp_s, steering_left_rad, desired_acceleration_mps2, speed_cap_mps]
```

The truck profile uses an 8 m/s target-speed ceiling, +0.3/-2 m/s² acceleration bounds,
±0.2618 rad steering and 3.14 rad/s steering-rate limits.
The preview target is `max(0, measured_speed + clipped_acceleration * 2 seconds)`,
then capped by the profile and request caps. Steering is negated once after limiting.

Native acceleration is sent as a nonzero limit, 0.3 for acceleration/holding or 2.0 for braking;
the target speed expresses the requested change in velocity. Zero is not used as a hold request.
These adapter semantics and the native controller's defaults must be checked together when tuning dynamics.

Malformed, expired, future or non-increasing atomic timestamps are rejected.
Atomic input temporarily suppresses the legacy scalar callbacks; do not publish both interfaces concurrently.
The truck's wall-clock watchdog holds only the last accepted complete command for at
most two seconds, then requests speed zero. This covers the measured CPU inference
cycle without accepting old images or replayed commands; an actual upstream loss is
still braked. Fresh accepted commands release the watchdog. The passenger profile
retains its separate behavior.

Select the truck profile after sourcing ROS Humble and the workspace:

```bash
ros2 run carla_control_publisher carla_control_publisher_node --ros-args -p control_profile:=truck -p use_sim_time:=true
```

For the complete scene use the launch file of `carla_bridge_bringup`; rebuild and restart the Bridge after changing these nodes.
Existing message checks use isolated ROS domain 73 and can be run from the repository root:

```bash
/usr/bin/python3 -m unittest discover -s Simulation/CARLA/ROS2/src/carla_control_publisher/test -p test_control_conventions.py -v
```


Handoff update (2026-10-22): recurrent curve stopping remains unresolved; the latest episode has valid pose synchronization and path_invalid/weak_geometry. The native tractor is coupled to the external planar trailer. See the current handoff before tuning or restarting.

# Vehicle speed and truck safety telemetry

The speed node uses CARLA snapshots when IMU messages arrive and publishes
`/vehicle/speed`. Truck safety is published separately by
`SynchronousTruckSafetyPublisher`, called by the scene process in
`carla_bridge_bringup/scripts/config_carla.py` with `control_profile:=truck`.

The scene owns `world.tick()`: after each tick, it samples all ten semantic rays
and publishes the result before advancing another frame. It checks the expected
frame before and after the query and discards inconsistent/RPC-failed samples.
This prevents the old IMU-triggered query from using a stale truck pose against
an already advanced world. A geometric filter excludes Truck hits inside the
ego bounding box; Truck hits ahead, including zero-distance front contacts,
remain obstacles. Truck semantic labels are not globally ignored.

The previous standalone `enable_truck_safety:=true` speed-node parameter is
rejected with a migration message. Use the current launch file and scene script
together. Passenger launch behavior is unchanged.

`/vehicle/truck_safety` is a reliable depth-one `std_msgs/msg/Float64MultiArray`:

| Index | Meaning |
| --- | --- |
| 0 | Minimum tagged-obstacle distance ahead of the bumper, meters; configured main-scene clear range = 60 |
| 1 / 2 | Signed actor pitch / roll, radians |
| 3 | Seconds since latest collision in simulation time; -1 means none |
| 4 | CARLA snapshot time, seconds |
| 5 | Wall-clock acquisition duration, seconds |

The C++ subscriber includes acquisition duration in freshness checks and ignores
duplicate simulation timestamps. RPC failure does not refresh the status.
Attitude comes from the actor transform rather than the unreliable IMU values
seen in earlier runs.

`/vehicle/collision_event` is a `std_msgs/msg/String` JSON record containing
`sim_time_s`, `other_actor_id`, `other_actor_type`, `side`, and `impulse`.
The synchronous sampler destroys only its own collision sensor on shutdown.

`/vehicle/truck_safety_debug` is a `std_msgs/msg/String` JSON record with frame,
frame consistency, filtered self-hit count, and closest retained hit label,
coordinates, distance, ray origin and ray position. A discarded sample publishes
an error diagnostic without refreshing `/vehicle/truck_safety`. This preserves
the C++ telemetry freshness protection. Near obstacles/self hits also appear as
`[TruckRay]` logs. Startup prints `Truck safety: synchronized with tick owner;
self filtering enabled`.

Ray sampling covers five lateral positions at heights 0.45 and 1.1 meters.
Road/ground labels and untagged visibility volumes are excluded. Sparse rays
can miss small or untagged obstacles; this simulator guard is not a complete
vehicle swept-volume or obstacle-avoidance planner.

The truck runtime configuration allows 2.5 seconds of brake response delay.
The native Ackermann loop has significant pedal response lag with this truck
physics profile (about 6.5 m to stop from 2.8 m/s in a separate measurement).
The current 60 m range accommodates the 8 m/s target ceiling and earlier braking without treating an empty
road's range limit as a nearby obstacle. Native Ackermann gains are explicitly configured and read back by the coupled runtime;
these settings are simulation calibration, not a guaranteed physical stopping
distance for arbitrary vehicle states.

## Motion state

The separate speed node publishes `/vehicle/speed`; `config_carla.py` owns synchronous safety and motion-state publication.

`/vehicle/truck_state` is a reliable `Float64MultiArray` with 13 values:

```text
[1, simulation_stamp_s, frame, bumper_world_x, bumper_world_y_left,
 yaw_left_rad, signed_speed_mps, yaw_rate_left_radps, wheel_angle_left_rad,
 wheelbase_m, bumper_to_rear_axle_m, throttle, brake]
```

This is a frozen-frame state at the bumper reference, not a map trajectory.
Geometry is measured and checked in `SynchronousTruckSafetyPublisher.measure_geometry`;
failure falls back to 5.8/6.8 m with a warning. Wheel-angle feedback can fall back to
`-control.steer * radians(25)`, which must be revisited if physical steering limits change.
The parameter inventory distinguishes configured values from runtime readback and unverified API units.



2026-10-22: vehicle state reception in VisionPilot now uses a separate rclcpp context from the camera. Do not infer current health from historical active status files: check frame progression and timestamps. Recurrent curve stopping with sync=ok and weak_geometry is still under investigation.

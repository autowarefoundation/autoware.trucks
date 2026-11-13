#!/usr/bin/env python3
"""Spawn the VisionPilot ego + sensors in CARLA and follow it with the spectator.

Passenger mode uses only the CARLA PythonAPI. Truck mode also publishes safety
telemetry between synchronous ticks via ROS 2. Needs the `carla` wheel matching this python
(drive.sh stages it from $CARLA_ROOT). Ego telemetry (speed, max_steer) is published
as ROS 2 topics by the `ego_telemetry` node inside the bridge container, so ROS never
crosses the host/container boundary (host<->container DDS delivery proved unreliable).

Sensors are enabled for CARLA's native --ros2 (camera published by the server itself).
The spawn point comes from the rig JSON ("spawn_index"); SPAWN_INDEX env overrides.
"""

import argparse
import json
import logging
import math
import os
import signal
import sys
import time
from pathlib import Path

import carla

from carla_bridge_bringup.npc_following import NpcFollowingGuard
from carla_bridge_bringup.spawn_selection import resolve_spawn_transform
from carla_bridge_bringup.vehicle_physics_config import (
    WHEEL_RULES, PhysicsConfigError, validate_physics_config)


def _check_versions(client):
    client_ver = client.get_client_version()
    server_ver = client.get_server_version()
    if client_ver.split("-")[0] != server_ver.split("-")[0]:
        logging.warning(
            "CARLA PythonAPI %s != server %s — API calls may segfault; stage the matching "
            "wheel from $CARLA_ROOT/PythonAPI/carla/dist (see drive.sh)",
            client_ver,
            server_ver,
        )
    else:
        logging.info("CARLA client/server version %s", server_ver)


def _setup_vehicle(world, config):
    logging.debug("Spawning vehicle: {}".format(config.get("type")))

    bp_library = world.get_blueprint_library()
    map_ = world.get_map()

    candidates = bp_library.filter(config.get("type"))
    if not candidates:
        raise RuntimeError(
            "No CARLA vehicle blueprint matches '{}'. "
            "Verify this CARLA 0.9.16 package includes the requested vehicle.".format(
                config.get("type")
            )
        )
    bp = candidates[0]
    bp.set_attribute("role_name", config.get("role_name", config.get("id")))
    bp.set_attribute("ros_name", config.get("id"))

    spawn_spec = config.get("spawn_transform")
    if spawn_spec:
        # Maps without spawn points (the PoV highway): project a rig-given road position instead.
        spawn_pt, spawn_info = resolve_spawn_transform(carla, world, map_, spawn_spec)
        logging.info("map %s: spawn_transform -> (%.2f, %.2f, %.2f) yaw %.1f %s",
                     map_.name, spawn_pt.location.x, spawn_pt.location.y, spawn_pt.location.z,
                     spawn_pt.rotation.yaw, spawn_info)
        vehicle = world.spawn_actor(bp, spawn_pt, attach_to=None)
        _apply_vehicle_physics(vehicle, config.get("physics", {}))
        return vehicle

    spawn_points = map_.get_spawn_points()
    for i in range(len(spawn_points)):
        waypt = map_.get_waypoint(spawn_points[i].location)
        logging.debug(
            "Spawn Point {}: road {} lane {} section {}".format(
                i, waypt.road_id, waypt.lane_id, waypt.section_id
            )
        )

    # Priority: SPAWN_INDEX env > "spawn_index" in the rig JSON > 0.
    default_idx = int(config.get("spawn_index", 0))
    idx = int(os.environ.get("SPAWN_INDEX", default_idx))
    if not 0 <= idx < len(spawn_points):
        raise IndexError(
            "SPAWN_INDEX {} out of range: map {} has {} spawn points (valid 0..{})".format(
                idx, map_.name, len(spawn_points), len(spawn_points) - 1
            )
        )
    logging.info(
        "map %s: using spawn index %d (rig default %d; override with SPAWN_INDEX)",
        map_.name,
        idx,
        default_idx,
    )
    spawn_pt = spawn_points[idx]

    vehicle = world.spawn_actor(bp, spawn_pt, attach_to=None)
    _apply_vehicle_physics(vehicle, config.get("physics", {}))
    return vehicle


def _wheel_snapshot(wheels):
    """Readable copy of the wheel list, used to prove what CARLA actually kept."""
    return [{
        "index": i,
        "tire_friction": w.tire_friction,
        "damping_rate": w.damping_rate,
        "long_stiff_value": w.long_stiff_value,
        "lat_stiff_value": w.lat_stiff_value,
        "lat_stiff_max_load": w.lat_stiff_max_load,
        "max_brake_torque": w.max_brake_torque,
        "max_handbrake_torque": w.max_handbrake_torque,
        "max_steer_angle": w.max_steer_angle,
        "radius": w.radius,
    } for i, w in enumerate(wheels)]


def _wheel_mismatches(expected, actual):
    """List (wheel index, field, expected, actual) for every wheel field that differs."""
    out = []
    for want, got in zip(expected, actual):
        for field, value in want.items():
            if field == "index":
                continue
            if not math.isclose(value, got[field], rel_tol=1e-6, abs_tol=1e-6):
                out.append((want["index"], field, value, got[field]))
    if len(expected) != len(actual):
        out.append((-1, "wheel_count", len(expected), len(actual)))
    return out


def _apply_vehicle_physics(vehicle, physics_config):
    """Apply optional rig-local vehicle physics overrides and verify them.

    Omitted keys retain the blueprint defaults. This keeps the passenger-car rig
    unchanged while allowing an independent truck rig to declare conservative
    single-body dynamics.

    physics.wheels is a property that returns a fresh list of fresh copies on every
    read, so the wheels must be read once, modified in place and written back as a
    whole. Writing ``physics.wheels = physics.wheels`` discards the modification,
    which is how every wheel override silently failed before 2026-10-21.
    The result is read back from CARLA and any field that did not take effect is
    logged as a warning.
    """
    if not physics_config:
        logging.info("Vehicle physics: using CARLA blueprint defaults")
        return

    parsed = validate_physics_config(physics_config)
    for warning in parsed["warnings"]:
        logging.warning("Vehicle physics config: %s", warning)

    physics = vehicle.get_physics_control()
    requested = {}

    scalar_fields = (
        "mass",
        "drag_coefficient",
        "max_rpm",
        "moi",
        "final_ratio",
        "gear_switch_time",
        "clutch_strength",
        "damping_rate_full_throttle",
        "damping_rate_zero_throttle_clutch_engaged",
        "damping_rate_zero_throttle_clutch_disengaged",
    )
    for field in scalar_fields:
        if field in physics_config:
            value = float(physics_config[field])
            setattr(physics, field, value)
            requested[field] = value

    if "use_gear_autobox" in physics_config:
        value = bool(physics_config["use_gear_autobox"])
        physics.use_gear_autobox = value
        requested["use_gear_autobox"] = value

    if "use_sweep_wheel_collision" in physics_config:
        value = bool(physics_config["use_sweep_wheel_collision"])
        physics.use_sweep_wheel_collision = value
        requested["use_sweep_wheel_collision"] = value

    if "center_of_mass" in physics_config:
        com = physics_config["center_of_mass"]
        physics.center_of_mass = carla.Vector3D(
            x=float(com["x"]), y=float(com["y"]), z=float(com["z"])
        )
        requested["center_of_mass"] = (float(com["x"]), float(com["y"]), float(com["z"]))

    if parsed["torque_curve"] is not None:
        physics.torque_curve = [carla.Vector2D(x=x, y=y) for x, y in parsed["torque_curve"]]
        requested["torque_curve"] = parsed["torque_curve"]
    if parsed["steering_curve"] is not None:
        physics.steering_curve = [carla.Vector2D(x=x, y=y) for x, y in parsed["steering_curve"]]
        requested["steering_curve"] = parsed["steering_curve"]
    if parsed["forward_gears"] is not None:
        physics.forward_gears = [
            carla.GearPhysicsControl(ratio=r, down_ratio=d, up_ratio=u)
            for r, d, u in parsed["forward_gears"]]
        requested["forward_gears"] = parsed["forward_gears"]

    wheel_config = physics_config.get("wheels", {})
    front_wheel_config = physics_config.get("front_wheels", {})
    by_index = parsed["wheels_by_index"]
    expected_wheels = None
    if wheel_config or front_wheel_config or by_index:
        wheels = list(physics.wheels)
        bad = sorted(i for i in by_index if i >= len(wheels))
        if bad:
            raise PhysicsConfigError("wheels_by_index %s: this vehicle has %d wheels (0..%d)"
                                     % (bad, len(wheels), len(wheels) - 1))
        for index, wheel in enumerate(wheels):
            # Order: all wheels, then the first axle (indices 0 and 1, front left/right on
            # CARLA vehicles), then one specific wheel. A later group wins.
            groups = [wheel_config]
            if index < 2:
                groups.append(front_wheel_config)
            groups.append(by_index.get(index, {}))
            for group in groups:
                for field in WHEEL_RULES:
                    if field in group:
                        setattr(wheel, field, float(group[field]))
        physics.wheels = wheels
        expected_wheels = _wheel_snapshot(wheels)
        requested["wheels"] = wheel_config
        requested["front_wheels"] = front_wheel_config
        requested["wheels_by_index"] = by_index

    vehicle.apply_physics_control(physics)
    logging.info("Vehicle physics overrides requested: %s", requested)

    readback = vehicle.get_physics_control()
    failed = []
    for field, wanted in requested.items():
        if field in ("wheels", "front_wheels", "wheels_by_index"):
            continue
        got = getattr(readback, field)
        if field in ("torque_curve", "steering_curve"):
            got = [(point.x, point.y) for point in got]
            same = len(got) == len(wanted) and all(
                math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-4)
                for pw, pg in zip(wanted, got) for a, b in zip(pw, pg))
        elif field == "forward_gears":
            got = [(g.ratio, g.down_ratio, g.up_ratio) for g in got]
            same = len(got) == len(wanted) and all(
                math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-4)
                for gw, gg in zip(wanted, got) for a, b in zip(gw, gg))
        elif field == "center_of_mass":
            got = (got.x, got.y, got.z)
            same = all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5) for a, b in zip(wanted, got))
        elif isinstance(wanted, bool):
            same = wanted == got
        else:
            same = math.isclose(wanted, got, rel_tol=1e-5, abs_tol=1e-5)
        if not same:
            failed.append((field, wanted, got))
    if expected_wheels is not None:
        actual_wheels = _wheel_snapshot(readback.wheels)
        failed.extend(("wheel[%d].%s" % (i, f), w, g)
                      for i, f, w, g in _wheel_mismatches(expected_wheels, actual_wheels))
        logging.info("Vehicle wheels readback: %s", actual_wheels)
    if failed:
        logging.warning("Vehicle physics NOT applied (field, requested, readback): %s", failed)
    else:
        logging.info("Vehicle physics readback matches every requested field")


def _setup_sensors(world, vehicle, sensors_config):
    bp_library = world.get_blueprint_library()

    sensors = []
    for sensor in sensors_config:
        logging.debug("Spawning sensor: {}".format(sensor))

        bp = bp_library.filter(sensor.get("type"))[0]
        bp.set_attribute("ros_name", sensor.get("id"))
        bp.set_attribute("role_name", sensor.get("id"))
        for key, value in sensor.get("attributes", {}).items():
            bp.set_attribute(str(key), str(value))

        wp = carla.Transform(
            location=carla.Location(
                x=sensor["spawn_point"]["x"],
                y=-sensor["spawn_point"]["y"],
                z=sensor["spawn_point"]["z"],
            ),
            rotation=carla.Rotation(
                roll=sensor["spawn_point"]["roll"],
                pitch=-sensor["spawn_point"]["pitch"],
                yaw=-sensor["spawn_point"]["yaw"],
            ),
        )

        sensors.append(world.spawn_actor(bp, wp, attach_to=vehicle))

        sensors[-1].enable_for_ros()

    return sensors


def _follow_vehicle(world, vehicle, spectator):
    vehicle_transform = vehicle.get_transform()
    location = vehicle_transform.location
    rotation = vehicle_transform.rotation

    # Compute offset behind the vehicle in its local frame
    offset_distance = 6.0  # meters behind the vehicle
    height = 2.5  # meters above

    yaw_rad = math.radians(rotation.yaw)

    dx = -offset_distance * math.cos(yaw_rad)
    dy = -offset_distance * math.sin(yaw_rad)

    offset_location = carla.Location(x=location.x + dx, y=location.y + dy, z=location.z + height)

    spectator.set_transform(carla.Transform(offset_location, rotation))


import random

def _setup_npc_traffic(world, traffic_manager, config, hero_spawn_index, hero_actor=None,
                       following_guard=None):
    bp_library = world.get_blueprint_library()
    map_ = world.get_map()
    spawn_points = map_.get_spawn_points()

    if config.get("spawn_transform") or not spawn_points:
        if config.get("npc_vehicles"):
            logging.warning("NPC traffic skipped: map %s has %d spawn points / the hero uses spawn_transform",
                            map_.name, len(spawn_points))
        return []

    following = config.get("npc_following", {})
    if following:
        if hero_actor is None:
            raise ValueError("npc_following requires the hero actor")
        for key in ("max_speed_mps", "distance_m", "spawn_exclusion_radius_m"):
            if not math.isfinite(float(following[key])) or float(following[key]) <= 0:
                raise ValueError("npc_following.{} must be finite and positive".format(key))
        seed = int(following.get("seed", 42))
        random.seed(seed)
        traffic_manager.set_random_device_seed(seed)

    npc_vehicles = []
    for npc in config.get("npc_vehicles", []):
        count = npc.get("count", 1)
        for _ in range(count):
            bp_filter = npc.get("type", "vehicle.*")
            candidates = bp_library.filter(bp_filter)
            if not candidates:
                logging.warning("No blueprint matches '%s', skipping", bp_filter)
                continue
            bp = random.choice(candidates)
            if bp.has_attribute("color"):
                color = random.choice(bp.get_attribute("color").recommended_values)
                bp.set_attribute("color", color)

            idx = npc.get("spawn_index")
            if idx is not None:
                if not 0 <= idx < len(spawn_points):
                    logging.warning("npc spawn_index %d out of range, skipping", idx)
                    continue
                spawn_pt = spawn_points[idx]
            else:
                # avoid the hero's spawn point and any already-used ones
                radius = float(following.get("spawn_exclusion_radius_m", 0.0))
                free = [p for i, p in enumerate(spawn_points)
                        if i != hero_spawn_index and p.location.distance(
                            spawn_points[hero_spawn_index].location) >= radius]
                if not free:
                    logging.warning("No NPC spawn point outside hero exclusion radius")
                    continue
                spawn_pt = random.choice(free)

            if following and spawn_pt.location.distance(spawn_points[hero_spawn_index].location) \
                    < float(following["spawn_exclusion_radius_m"]):
                logging.info("Skipping NPC spawn inside hero exclusion radius")
                continue

            actor = world.try_spawn_actor(bp, spawn_pt)
            if actor is None:
                logging.warning("Failed to spawn NPC (spawn point likely occupied)")
                continue

            if npc.get("autopilot", True):
                actor.set_autopilot(True, traffic_manager.get_port())
                if following:
                    # Traffic Manager's absolute desired speed is in km/h.
                    traffic_manager.set_desired_speed(actor, float(following["max_speed_mps"]) * 3.6)
                    traffic_manager.distance_to_leading_vehicle(actor, float(following["distance_m"]))
                    traffic_manager.ignore_vehicles_percentage(actor, 0.0)
                    traffic_manager.collision_detection(actor, hero_actor, True)
                    traffic_manager.auto_lane_change(actor, bool(following.get("auto_lane_change", False)))
                    if following_guard is not None:
                        following_guard.register(actor)

            logging.info("NPC spawned: id=%d type=%s autopilot=%s", actor.id, actor.type_id,
                         npc.get("autopilot", True))

            npc_vehicles.append(actor)

    logging.info("Spawned %d NPC vehicles", len(npc_vehicles))
    if following:
        logging.info("NPC following: max=%.2fm/s distance=%.1fm hero_collision=enabled lane_change=%s",
                     following["max_speed_mps"], following["distance_m"],
                     following.get("auto_lane_change", False))
    return npc_vehicles


def main(args):

    world = None
    vehicle = None
    sensors = []
    original_settings = None
    npc_vehicles = []
    safety_node = None
    safety_ros = None
    trailer_runtime = None

    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(60.0)
        _check_versions(client)

        logging.info("Loading CARLA map %s", args.map_name)
        client.load_world(args.map_name)

        world = client.get_world()

        with open(args.file) as f:
            config = json.load(f)

        # Synchronous mode: this client explicitly drives the sim clock via world.tick(),
        # so each step advances by exactly fixed_delta_seconds. This removes the
        # wall-clock jitter seen in async mode (sensor_tick is measured in sim-time,
        # so async render-time variance made camera frame spacing uneven even though
        # the average rate looked close to the sensor_tick target).
        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.1  # must match sensor_tick in the sensor JSON
        if config.get("trailer_dynamics", {}).get("enabled", False):
            settings.substepping = True
            settings.max_substep_delta_time = 0.01
            settings.max_substeps = 16
        world.apply_settings(settings)

        traffic_manager = client.get_trafficmanager(args.traffic_manager_port)
        traffic_manager.set_synchronous_mode(True)

        trailer_options = config.get("trailer_dynamics", {})
        if trailer_options.get("enabled", False):
            module_root = Path(trailer_options["module_root"])
            if not module_root.is_absolute():
                module_root = Path(args.file).resolve().parent / module_root
            module_root = module_root.resolve()
            if not (module_root / "native_coupling" / "runtime.py").is_file():
                raise RuntimeError("Missing trailer module root: %s" % module_root)
            sys.path.insert(0, str(module_root))
            from native_coupling.runtime import TrailerRuntime
            # Calibration happens before the hero, sensors and NPCs exist.
            trailer_runtime = TrailerRuntime(carla, client, world, config, args.file,
                                             _apply_vehicle_physics)

        vehicle = _setup_vehicle(world, config)
        if trailer_runtime is not None:
            vehicle.apply_control(carla.VehicleControl(brake=1.0))
            client.apply_batch_sync([], False)
            world.tick()
            world.tick()
            _apply_vehicle_physics(vehicle, config.get("physics", {}))
            client.apply_batch_sync([], False)
            world.tick()
            trailer_runtime.bind(vehicle)
        sensors = _setup_sensors(world, vehicle, config.get("sensors", []))

        if args.control_profile == 'truck':
            import rclpy
            from rclpy.signals import SignalHandlerOptions
            from carla_vehicle_speed_publisher.synchronous_truck_safety import SynchronousTruckSafetyPublisher
            from carla_vehicle_speed_publisher.truck_telemetry import CorridorConfig
            from carla_vehicle_speed_publisher.gear_schedule import GearSchedule
            # Keep this scene's KeyboardInterrupt/cleanup behavior. ROS only
            # publishes here; it does not own the loop or its signal handlers.
            rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
            safety_ros = rclpy
            safety_node = SynchronousTruckSafetyPublisher(
                world, vehicle, distance_m=config.get('safety_ray_distance_m',20.0),
                corridor=CorridorConfig.from_json(config.get('safety_corridor')),
                gear_schedule=GearSchedule.from_json(config.get('gear_schedule')))

        following = config.get("npc_following", {})
        npc_guard = (NpcFollowingGuard(client, traffic_manager, vehicle, following)
                     if following and following.get("guard_enabled", True) else None)

        # Spawn additional vehicles
        npc_vehicles = _setup_npc_traffic(world, traffic_manager, config,
                                        config.get("spawn_index", 0), vehicle, npc_guard)

        initial_frame = world.tick()
        if safety_node is not None:
            safety_node.publish_after_tick(initial_frame)

        if args.autopilot:
            vehicle.set_autopilot(True)

        spectator = world.get_spectator()

        logging.info("Running... (ego up; telemetry is published by the bridge container)")

        TARGET_HZ = 10.0
        TARGET_PERIOD = 1.0 / TARGET_HZ

        while True:
            loop_start = time.time()

            if safety_ros is not None and safety_node is not None:
                # Receive at most the commands already queued before this
                # frame; the scene process remains the sole tick owner.
                safety_ros.spin_once(safety_node, timeout_sec=0.0)
                safety_node.apply_control_before_tick(settings.fixed_delta_seconds)

            if npc_guard is not None:
                try:
                    npc_guard.update(world.get_snapshot())
                except (RuntimeError, ValueError) as error:
                    logging.error("NPC guard unavailable; stopping owned NPCs: %s", error)
                    npc_guard.emergency_stop_all()

            if trailer_runtime is not None:
                trailer_runtime.before_tick()
            frame = world.tick()  # waits until this physics/sensor frame is complete
            if trailer_runtime is not None:
                trailer_runtime.after_tick(frame)
            # This process owns the clock. Freeze the world while querying all
            # ten rays, then publish before the next tick can move the truck.
            if safety_node is not None:
                safety_node.publish_after_tick(frame)
            if trailer_runtime is not None and trailer_runtime.visual is not None:
                trailer_runtime.visual.follow_spectator(spectator)
            else:
                _follow_vehicle(world, vehicle, spectator)

            elapsed = time.time() - loop_start
            sleep_time = TARGET_PERIOD - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nCancelled by user. Bye!")

    finally:
        # Block further KeyboardInterrupts during cleanup
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        try:
            if trailer_runtime is not None:
                trailer_runtime.close()
            if safety_node is not None:
                safety_node.destroy_node()
            if safety_ros is not None and safety_ros.ok():
                safety_ros.shutdown()
            if original_settings:
                logging.info("Restoring original settings")
                world.apply_settings(original_settings)

            for sensor in sensors:
                if sensor.is_alive:
                    logging.debug("Destroying sensor: {}".format(sensor.type_id))
                sensor.destroy()

            for npc_actor in npc_vehicles:
                if npc_actor.is_alive:
                    npc_actor.destroy()

            if vehicle:
                if vehicle.is_alive:
                    logging.debug("Destroying vehicle: {}".format(vehicle.type_id))
                vehicle.destroy()

        finally:
            # Re-enable KeyboardInterrupt handling
            signal.signal(signal.SIGINT, signal.default_int_handler)


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description="CARLA ROS2 native")
    argparser.add_argument(
        "--host",
        metavar="H",
        default="localhost",
        help="IP of the host CARLA Simulator (default: localhost)",
    )
    argparser.add_argument(
        "--port",
        metavar="P",
        default=2000,
        type=int,
        help="TCP port of CARLA Simulator (default: 2000)",
    )
    argparser.add_argument("-f", "--file", default="", required=True, help="File to be executed")
    argparser.add_argument('--traffic-manager-port',type=int,default=8000,
                           help='Independent private tests must use a different Traffic Manager port')
    argparser.add_argument('--control-profile', choices=('passenger', 'truck'), default='passenger',
                           help='Truck profile samples safety telemetry in the tick owner')
    argparser.add_argument(
        "-v", "--verbose", action="store_true", dest="debug", help="print debug information"
    )
    argparser.add_argument(
        "-a",
        "--autopilot",
        action="store_true",
        dest="autopilot",
        help="turn on autopilot for the vehicle",
    )
    argparser.add_argument(
        "-m", "--map-name",
        default="Town04",
        help="CARLA map to load (default: Town04)",
    )

    args = argparser.parse_args()

    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(format="%(levelname)s: %(message)s", level=log_level)

    logging.info("Listening to server %s:%s", args.host, args.port)

    main(args)

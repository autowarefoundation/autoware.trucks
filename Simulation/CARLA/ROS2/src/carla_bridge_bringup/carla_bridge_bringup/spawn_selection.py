"""Hero spawn for maps that ship no spawn points (e.g. the PoV highway).

The rig gives a CARLA-frame (x, y) on a driving lane and the expected driving direction.  The point is projected
onto the road network; the lane centre, its true heading and the ground height under it are used, and the request
is refused when the lane is not where the rig says it is or runs the other way (a sign or frame mistake would
otherwise put the truck on the wrong carriageway silently).
"""
import math

_ALLOWED = {"x", "y", "yaw_deg", "z_clearance_m", "max_lane_offset_m", "max_yaw_error_deg",
            "use_ground_projection", "_note"}


def parse_spawn_transform(spec):
    if not isinstance(spec, dict):
        raise ValueError("spawn_transform must be an object")
    unknown = set(spec) - _ALLOWED
    if unknown:
        raise ValueError("unknown spawn_transform keys: %s" % sorted(unknown))
    for key in ("x", "y", "yaw_deg"):
        if key not in spec or not isinstance(spec[key], (int, float)) or not math.isfinite(spec[key]):
            raise ValueError("spawn_transform.%s must be a finite number" % key)
    out = {"x": float(spec["x"]), "y": float(spec["y"]), "yaw_deg": float(spec["yaw_deg"]),
           "z_clearance_m": float(spec.get("z_clearance_m", 0.5)),
           "max_lane_offset_m": float(spec.get("max_lane_offset_m", 1.5)),
           "max_yaw_error_deg": float(spec.get("max_yaw_error_deg", 15.0)),
           "use_ground_projection": bool(spec.get("use_ground_projection", True))}
    if not 0.1 <= out["z_clearance_m"] <= 3.0:
        raise ValueError("spawn_transform.z_clearance_m must be in [0.1, 3]")
    if not 0.0 < out["max_lane_offset_m"] <= 5.0:
        raise ValueError("spawn_transform.max_lane_offset_m must be in (0, 5]")
    if not 0.0 < out["max_yaw_error_deg"] <= 90.0:
        raise ValueError("spawn_transform.max_yaw_error_deg must be in (0, 90]")
    return out


def _wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0


def resolve_spawn_transform(carla, world, map_, spec):
    """Return (carla.Transform, info dict) for the hero, or raise ValueError with the reason."""
    p = parse_spawn_transform(spec)
    wp = map_.get_waypoint(carla.Location(x=p["x"], y=p["y"], z=0.0), project_to_road=True,
                           lane_type=carla.LaneType.Driving)
    if wp is None:
        raise ValueError("no driving lane near (%.2f, %.2f) on map %s" % (p["x"], p["y"], getattr(map_, "name", "?")))
    loc, rot = wp.transform.location, wp.transform.rotation
    offset = math.hypot(loc.x - p["x"], loc.y - p["y"])
    if offset > p["max_lane_offset_m"]:
        raise ValueError("spawn_transform (%.2f, %.2f) is %.2f m from the nearest driving lane centre (limit %.2f m)"
                         % (p["x"], p["y"], offset, p["max_lane_offset_m"]))
    yaw_error = abs(_wrap_deg(rot.yaw - p["yaw_deg"]))
    if yaw_error > p["max_yaw_error_deg"]:
        raise ValueError("lane at (%.2f, %.2f) runs at yaw %.1f deg but spawn_transform expects %.1f deg "
                         "(%.1f deg apart; wrong carriageway or a frame/sign mistake)"
                         % (p["x"], p["y"], rot.yaw, p["yaw_deg"], yaw_error))
    ground_z, source = loc.z, "waypoint"
    if p["use_ground_projection"] and getattr(world, "ground_projection", None) is not None:
        try:
            hit = world.ground_projection(carla.Location(x=loc.x, y=loc.y, z=loc.z + 50.0), 100.0)
        except RuntimeError:
            hit = None
        if hit is not None and getattr(hit, "location", None) is not None:
            if abs(hit.location.z - loc.z) <= 3.0:
                ground_z, source = hit.location.z, "ground_projection"
            else:
                source = "waypoint (ground projection %.2f m away was rejected)" % (hit.location.z - loc.z)
    transform = carla.Transform(carla.Location(x=loc.x, y=loc.y, z=ground_z + p["z_clearance_m"]),
                                carla.Rotation(pitch=rot.pitch, yaw=rot.yaw, roll=0.0))
    info = {"road_id": getattr(wp, "road_id", None), "lane_id": getattr(wp, "lane_id", None),
            "lane_offset_m": offset, "yaw_error_deg": yaw_error, "ground_z": ground_z, "z_source": source,
            "lane_width_m": getattr(wp, "lane_width", None)}
    return transform, info

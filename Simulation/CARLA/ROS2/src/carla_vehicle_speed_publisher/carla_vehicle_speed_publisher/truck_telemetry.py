"""CARLA-only forward clearance used by the simulation recovery supervisor.

Ten horizontal rays sample a bumper-width corridor at two heights. This is a
simulation guard, not a perception model or a complete swept-volume planner.
RPC failure is propagated so the caller cannot report an unknown corridor clear.
"""
from dataclasses import dataclass
import math
import queue
import time

import carla


def signed_radians(degrees):
    return math.radians((degrees + 180.0) % 360.0 - 180.0)


_CORRIDOR_KEYS = {'enabled', 'half_width_m', 'close_margin_m', 'close_reaction_s', 'decel_mps2',
                  'step_m', 'max_points', 'off_lane_tolerance_m', 'max_heading_error_deg'}


@dataclass(frozen=True)
class CorridorConfig:
    """Lane-corridor filter for the ray fan (simulation guard, uses the CARLA map).

    A ray hit counts as an obstacle only if it lies within half_width_m of the centre line of the
    lane the truck is driving in, OR within the close-range emergency distance
    close_margin_m + v*close_reaction_s + v^2/(2*decel_mps2), which is counted unconditionally so a
    truck that leaves its lane towards a wall is still protected. decel_mps2 should match
    truck_safety.brake_capability_mps2 in the VisionPilot conf.
    """
    enabled: bool = False
    half_width_m: float = 2.25
    close_margin_m: float = 2.0
    close_reaction_s: float = 0.6
    decel_mps2: float = 6.0
    step_m: float = 1.0
    max_points: int = 800
    off_lane_tolerance_m: float = 1.0
    max_heading_error_deg: float = 45.0

    @classmethod
    def from_json(cls, value):
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError('safety_corridor must be an object')
        unknown = [k for k in value if k not in _CORRIDOR_KEYS and not k.startswith('_')]
        if unknown:
            raise ValueError('unknown safety_corridor key: ' + ', '.join(unknown))
        config = cls(**{k: v for k, v in value.items() if k in _CORRIDOR_KEYS})
        if type(config.enabled) is not bool:
            raise ValueError('safety_corridor.enabled must be boolean')
        for key in _CORRIDOR_KEYS - {'enabled', 'max_points'}:
            number = getattr(config, key)
            if isinstance(number, bool) or not isinstance(number, (int, float)) \
                    or not math.isfinite(number) or number <= 0.0:
                raise ValueError('safety_corridor.%s must be a finite positive number' % key)
        if type(config.max_points) is not int or config.max_points < 10:
            raise ValueError('safety_corridor.max_points must be an integer >= 10')
        if config.half_width_m < 1.5 or config.half_width_m > 6.0:
            raise ValueError('safety_corridor.half_width_m must be within [1.5, 6]')
        return config


class LaneCorridor:
    """Centre-line polylines of the lane ahead plus the close-range override (pure geometry)."""

    def __init__(self, polylines, close_range_m, half_width_m):
        self.polylines = [list(p) for p in polylines if len(p) >= 1]
        self.close_range_m = float(close_range_m)
        self.half_width_m = float(half_width_m)

    def lateral_offset(self, x, y):
        best = math.inf
        for line in self.polylines:
            if len(line) == 1:
                best = min(best, math.hypot(x - line[0][0], y - line[0][1]))
                continue
            for (ax, ay), (bx, by) in zip(line, line[1:]):
                dx, dy = bx - ax, by - ay
                length2 = dx * dx + dy * dy
                u = 0.0 if length2 <= 0.0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / length2))
                best = min(best, math.hypot(x - (ax + u * dx), y - (ay + u * dy)))
        return best

    def accepts(self, x, y, distance_m):
        """True if a hit at world (x, y), distance_m from the ray start, must be treated as blocking."""
        return distance_m <= self.close_range_m or self.lateral_offset(x, y) <= self.half_width_m


def build_lane_corridor(carla_map, transform, speed_mps, range_m, config):
    """Corridor of the driving lane under the truck, or None when it must not be used.

    None (= no filtering, every hit counts) is returned whenever the lane cannot be trusted: no
    driving lane under the truck, the truck lies off the lane, or it is not roughly aligned with it.
    """
    waypoint = carla_map.get_waypoint(transform.location, project_to_road=True,
                                      lane_type=carla.LaneType.Driving)
    if waypoint is None:
        return None
    centre = waypoint.transform.location
    offset = math.hypot(transform.location.x - centre.x, transform.location.y - centre.y)
    if offset > waypoint.lane_width / 2.0 + config.off_lane_tolerance_m:
        return None
    heading_error = (transform.rotation.yaw - waypoint.transform.rotation.yaw + 180.0) % 360.0 - 180.0
    if abs(heading_error) > config.max_heading_error_deg:
        return None
    polylines, budget = [], [config.max_points]
    # Follow every successor so a fork keeps all branches in the corridor (more hits count, never fewer).
    stack = [(waypoint, [(centre.x, centre.y)], 0.0)]
    while stack:
        current, line, travelled = stack.pop()
        while travelled < range_m + config.step_m and budget[0] > 0:
            successors = current.next(config.step_m)
            if not successors:
                break
            travelled += config.step_m
            if len(successors) > 1:
                for branch in successors[1:]:
                    location = branch.transform.location
                    stack.append((branch, [line[-1], (location.x, location.y)], travelled))
            current = successors[0]
            location = current.transform.location
            line.append((location.x, location.y))
            budget[0] -= 1
        polylines.append(line)
    close_range = config.close_margin_m + speed_mps * config.close_reaction_s \
        + speed_mps * speed_mps / (2.0 * config.decel_mps2)
    return LaneCorridor(polylines, close_range, config.half_width_m)


def forward_clearance(world, transform, bounding_box, distance_m=12.0, *,
                      ego_transform=None, diagnostics=None, corridor=None):
    # Town04 contains untagged visibility volumes above the drivable surface.
    # They can return zero-distance NONE hits even on an empty lane. This guard
    # covers semantically tagged obstacles; untagged geometry is not covered.
    ignored = {carla.CityObjectLabel.NONE, carla.CityObjectLabel.Roads, carla.CityObjectLabel.RoadLines,
               carla.CityObjectLabel.Ground, carla.CityObjectLabel.Terrain,
               carla.CityObjectLabel.Sky}
    front = bounding_box.location.x + bounding_box.extent.x + 0.15
    half_width = bounding_box.extent.y + 0.20
    closest = distance_m
    ego_transform = transform if ego_transform is None else ego_transform
    if diagnostics is not None:
        diagnostics.update(self_hits=0, closest_hit=None)
        if corridor is not None:
            diagnostics['corridor'] = {'close_range_m': corridor.close_range_m, 'ignored_hits': 0,
                                       'closest_ignored': None}
    for height in (0.45, 1.1):
        for fraction in (-1.0, -0.5, 0.0, 0.5, 1.0):
            y = bounding_box.location.y + half_width * fraction
            start = transform.transform(carla.Location(x=front, y=y, z=height))
            end = transform.transform(carla.Location(x=front + distance_m, y=y, z=height))
            for point in world.cast_ray(start, end):
                if point.label in ignored:
                    continue
                # cast_ray exposes a semantic label, not an actor ID. Exclude
                # only Truck hits geometrically inside our own body. A truck
                # ahead (including a zero-distance hit outside our bumper)
                # remains an obstacle. Production sampling also freezes the
                # simulation between tick and query, preventing stale origins.
                if point.label == carla.CityObjectLabel.Truck \
                        and bounding_box.contains(point.location, ego_transform):
                    if diagnostics is not None:
                        diagnostics['self_hits'] += 1
                    continue
                distance = start.distance(point.location)
                if not math.isfinite(distance):
                    raise ValueError("Non-finite CARLA ray distance")
                if corridor is not None and not corridor.accepts(
                        point.location.x, point.location.y, distance):
                    if diagnostics is not None:
                        info = diagnostics['corridor']
                        info['ignored_hits'] += 1
                        previous = info['closest_ignored']
                        if previous is None or distance < previous['distance_m']:
                            info['closest_ignored'] = {
                                'label': str(point.label), 'distance_m': distance,
                                'lateral_m': corridor.lateral_offset(point.location.x, point.location.y),
                                'point': [point.location.x, point.location.y, point.location.z]}
                    continue
                if distance <= closest:
                    closest = max(0.0, distance)
                    if diagnostics is not None:
                        diagnostics['closest_hit'] = {
                            'label': str(point.label), 'distance_m': closest,
                            'point': [point.location.x, point.location.y, point.location.z],
                            'ray_start': [start.x, start.y, start.z],
                            'height_m': height, 'lateral_fraction': fraction}
    return closest


@dataclass
class TruckSafetySample:
    data: list
    collisions: list
    diagnostics: dict


class SynchronousTruckSampler:
    """Sample only between ticks owned by the caller.

    The caller must finish world.tick(), call sample(returned_frame), and only
    then advance the next frame. Frame checks reject an external tick/cache
    mismatch; this class never advances the world itself. Collision callbacks
    may enqueue events independently, but all geometry uses one frozen frame.
    """
    def __init__(self, world, hero, distance_m=20.0, corridor=None):
        self.world = world
        self.hero_id = hero.id
        self.corridor_config = corridor if corridor is not None and corridor.enabled else None
        # get_map() downloads the whole map; fetch it once, only when the filter is on.
        self.carla_map = world.get_map() if self.corridor_config is not None else None
        self.box = hero.bounding_box
        if not math.isfinite(distance_m) or distance_m <= 0.0:
            raise ValueError('Truck ray range must be finite and positive')
        self.distance_m = float(distance_m)
        self.events = queue.SimpleQueue()
        self.last_collision_time = -1.0
        self.pending_collisions = []
        self.sensor = None
        if not world.get_settings().synchronous_mode:
            raise RuntimeError('Truck safety sampling requires a synchronous tick owner')
        bp = world.get_blueprint_library().find('sensor.other.collision')
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=hero)
        self.sensor.listen(lambda event: self.events.put(collision_record(event)))

    def sample(self, expected_frame):
        started = time.monotonic()
        before = self.world.get_snapshot()
        if before.frame != expected_frame:
            raise RuntimeError('Truck safety frame mismatch: expected {}, got {}'.format(
                expected_frame, before.frame))
        hero = before.find(self.hero_id)
        if hero is None:
            raise RuntimeError('Truck safety hero missing from snapshot')
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            self.last_collision_time = max(self.last_collision_time, event['sim_time_s'])
            self.pending_collisions.append(event)
        transform = hero.get_transform()
        diagnostics = {'frame': before.frame, 'frame_consistent': False,
                       'range_m': self.distance_m}
        corridor = None
        if self.corridor_config is not None:
            velocity = hero.get_velocity()
            speed = math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)
            corridor = build_lane_corridor(self.carla_map, transform, speed, self.distance_m,
                                           self.corridor_config)
            diagnostics['corridor_active'] = corridor is not None
        clearance = forward_clearance(self.world, transform, self.box, self.distance_m,
                                      ego_transform=transform, diagnostics=diagnostics,
                                      corridor=corridor)
        after = self.world.get_snapshot()
        if after.frame != before.frame:
            # Do not publish either a false zero or a false clear reading.
            raise RuntimeError('Truck safety world advanced during rays: {} -> {}'.format(
                before.frame, after.frame))
        diagnostics['frame_consistent'] = True
        stamp = before.timestamp.elapsed_seconds
        collision_age = -1.0 if self.last_collision_time < 0.0 else max(
            0.0, stamp - self.last_collision_time)
        data = [clearance, signed_radians(transform.rotation.pitch),
                signed_radians(transform.rotation.roll), collision_age,
                stamp, time.monotonic() - started]
        events, self.pending_collisions = self.pending_collisions, []
        return TruckSafetySample(data, events, diagnostics)

    def close(self):
        if self.sensor is not None:
            try:
                self.sensor.stop()
                self.sensor.destroy()
            except RuntimeError:
                pass
            self.sensor = None


def collision_record(event):
    """Classify the other actor's position in the sensor/ego frame."""
    record = {"sim_time_s": event.timestamp, "other_actor_id": event.other_actor.id,
              "other_actor_type": event.other_actor.type_id, "side": "unknown",
              "impulse": event.normal_impulse.length()}
    try:
        relative = event.other_actor.get_location() - event.transform.location
        forward = event.transform.get_forward_vector()
        right = event.transform.get_right_vector()
        along = relative.x * forward.x + relative.y * forward.y
        across = relative.x * right.x + relative.y * right.y
        record["side"] = ("front" if along >= 0 else "rear") if abs(along) >= abs(across) \
            else ("right" if across >= 0 else "left")
    except RuntimeError:
        pass  # Actor may have disappeared before its location could be queried.
    return record

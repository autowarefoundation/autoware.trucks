"""Independent, simulation-only braking for NPCs approaching the truck.

Traffic Manager still drives normally. Its desired speed is reduced using the
actual bumper gap. Inside the stopping envelope we unregister that NPC from TM
and hold the brake, so TM cannot overwrite the intervention. Only NPCs explicitly
registered by this scene are controlled; the hero is never controlled here.
"""
from dataclasses import dataclass
import logging
import math

import carla


@dataclass(frozen=True)
class FollowingDecision:
    speed_cap_mps: float
    brake: bool = False
    gap_m: float = math.inf
    stop_gap_m: float = 0.0
    reason: str = 'clear'


def _bounds(vertices, origin, forward, right):
    along, across, height = [], [], []
    for vertex in vertices:
        delta = vertex - origin
        along.append(delta.dot(forward))
        across.append(delta.dot(right))
        height.append(vertex.z)
    return min(along), max(along), min(across), max(across), min(height), max(height)


def following_decision(npc, npc_box, hero, hero_box, config):
    """Use actual oriented boxes, including truck overhang and lane straddling.

    Both boxes are projected onto the NPC's horizontal axes. This deliberately
    overestimates an angled truck's footprint. A short constant-velocity lateral
    prediction also catches a truck drifting into the NPC's corridor. No map lane
    membership check is used: an off-center truck must remain an obstacle.
    """
    max_speed = float(config['max_speed_mps'])
    transform = npc.get_transform()
    yaw = math.radians(transform.rotation.yaw)
    forward = carla.Vector3D(x=math.cos(yaw), y=math.sin(yaw))
    right = carla.Vector3D(x=-forward.y, y=forward.x)
    origin = transform.location
    own = _bounds(npc_box.get_world_vertices(transform), origin, forward, right)
    other = _bounds(hero_box.get_world_vertices(hero.get_transform()), origin, forward, right)
    # Separate decks/overpasses and vehicles already entirely behind this NPC.
    if other[4] > own[5] + 0.5 or own[4] > other[5] + 0.5 or other[1] < own[0]:
        return FollowingDecision(max_speed)
    gap = other[0] - own[1]
    velocity = npc.get_velocity()
    lead_velocity = hero.get_velocity()
    lateral_motion = (lead_velocity - velocity).dot(right) * config['prediction_s']
    swept_left = min(other[2], other[2] + lateral_motion)
    swept_right = max(other[3], other[3] + lateral_motion)
    margin = config['lateral_margin_m']
    if swept_left > own[3] + margin or swept_right < own[2] - margin:
        return FollowingDecision(max_speed)
    speed = max(0.0, velocity.dot(forward))
    lead_speed = lead_velocity.dot(forward)
    # Assume the truck may stop immediately. Do not subtract its stopping
    # distance: recovery stops and path invalidation can happen abruptly.
    stop_gap = (config['min_gap_m'] + config['reaction_s'] * speed
                + speed * speed / (2.0 * config['brake_mps2']))
    cap = max(0.0, min(max_speed, lead_speed
                      + (gap - config['distance_m']) / config['time_headway_s']))
    if gap <= stop_gap:
        return FollowingDecision(0.0, True, gap, stop_gap, 'stopping_distance')
    return FollowingDecision(cap, False, gap, stop_gap,
                             'following' if cap < max_speed else 'clear')


class NpcFollowingGuard:
    DEFAULTS = {
        'min_gap_m': 4.0,
        'reaction_s': 1.0,
        'brake_mps2': 3.0,
        'time_headway_s': 2.0,
        'lateral_margin_m': 0.5,
        'prediction_s': 1.5,
        'release_gap_m': 6.0,
        'release_hold_s': 1.0,
    }

    def __init__(self, client, traffic_manager, hero, config):
        self.client = client
        self.tm = traffic_manager
        self.hero_id = hero.id
        self.hero_actor = hero
        self.hero_box = hero.bounding_box
        self.config = dict(self.DEFAULTS, **config)
        for key in (*self.DEFAULTS, 'max_speed_mps', 'distance_m'):
            value = float(self.config[key])
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError('npc_following.{} must be finite and positive'.format(key))
            self.config[key] = value
        if self.config['release_gap_m'] <= self.config['min_gap_m']:
            raise ValueError('NPC release gap must exceed minimum gap')
        self.actors = {}
        self.held = {}
        self.release_since = {}
        self.last_log = {}
        logging.info('NPC guard enabled: bumper gap=%.1fm reaction=%.1fs brake=%.1fm/s2',
                     self.config['min_gap_m'], self.config['reaction_s'],
                     self.config['brake_mps2'])

    def register(self, actor):
        if actor.id == self.hero_id:
            raise ValueError('NPC guard cannot control the hero')
        self.actors[actor.id] = (actor, actor.bounding_box)

    def _hold(self, actor):
        if actor.id not in self.held:
            steer = actor.get_control().steer
            actor.set_autopilot(False, self.tm.get_port())
            self.held[actor.id] = steer
        return carla.command.ApplyVehicleControl(actor.id, carla.VehicleControl(
            throttle=0.0, brake=1.0, steer=self.held[actor.id]))

    def update(self, snapshot):
        stamp = snapshot.timestamp.elapsed_seconds
        hero = snapshot.find(self.hero_id)
        commands = []
        for actor_id, (actor, bbox) in list(self.actors.items()):
            npc = snapshot.find(actor_id)
            if npc is None:
                self.actors.pop(actor_id)
                self.held.pop(actor_id, None)
                self.release_since.pop(actor_id, None)
                continue
            decision = (following_decision(npc, bbox, hero, self.hero_box, self.config)
                        if hero is not None else
                        FollowingDecision(0.0, True, reason='hero_unavailable'))
            # Release only once the truck has pulled away or left the corridor.
            # Merely stopping the NPC must not cause a brake/release oscillation.
            if actor_id in self.held and not decision.brake:
                ready = (decision.gap_m >= self.config['release_gap_m']
                         and decision.speed_cap_mps > 0.2)
                if ready:
                    since = self.release_since.setdefault(actor_id, stamp)
                    if stamp - since >= self.config['release_hold_s']:
                        actor.set_autopilot(True, self.tm.get_port())
                        self.tm.set_desired_speed(actor, decision.speed_cap_mps * 3.6)
                        self.tm.distance_to_leading_vehicle(actor, self.config['distance_m'])
                        self.tm.ignore_vehicles_percentage(actor, 0.0)
                        self.tm.collision_detection(actor, self.hero_actor, True)
                        self.tm.auto_lane_change(actor, bool(self.config.get('auto_lane_change', False)))
                        self.held.pop(actor_id)
                        self.release_since.pop(actor_id, None)
                        logging.info('[NpcGuard] actor=%d mode=RELEASE gap=%.2fm cap=%.2fm/s',
                                     actor_id, decision.gap_m, decision.speed_cap_mps)
                else:
                    self.release_since.pop(actor_id, None)
            elif decision.brake:
                self.release_since.pop(actor_id, None)

            if decision.brake or actor_id in self.held:
                commands.append(self._hold(actor))
                mode = 'BRAKE'
            else:
                self.tm.set_desired_speed(actor, decision.speed_cap_mps * 3.6)
                mode = 'FOLLOW' if decision.reason == 'following' else 'CLEAR'
            last_mode, last_stamp = self.last_log.get(actor_id, ('CLEAR', -math.inf))
            if mode != last_mode or (mode != 'CLEAR' and stamp - last_stamp >= 1.0):
                logging.info('[NpcGuard] actor=%d mode=%s reason=%s gap=%.2fm stop=%.2fm cap=%.2fm/s',
                             actor_id, mode, decision.reason, decision.gap_m,
                             decision.stop_gap_m, decision.speed_cap_mps)
                self.last_log[actor_id] = (mode, stamp)
        if commands:
            self.client.apply_batch_sync(commands, False)

    def emergency_stop_all(self):
        """A failed guard update must not leave its NPCs accelerating blindly."""
        commands = [self._hold(actor) for actor, _ in self.actors.values() if actor.is_alive]
        self.release_since.clear()
        if commands:
            self.client.apply_batch_sync(commands, False)

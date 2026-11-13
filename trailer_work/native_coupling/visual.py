"""Cooked-mesh visual proxy driven solely by the existing trailer state.

This is a dimensioned placeholder, not another dynamics or collision solver.
Prepare the next sensor frame before tick, audit its prediction error after tick,
then anchor the display to the observed hitch. Never call world.tick here.
"""
from dataclasses import dataclass
import csv
import itertools
import logging
import math
import time

from planar_dynamics.model import BodyState, _rotate

# The render-time hitch check compares the displayed trailer with the planar prediction.  It is a display
# consistency audit, not a vehicle protection: a small excursion over the configured bound is logged and
# counted; the scene stops only for a large single-frame error or an excursion that persists.
RENDER_ABORT_ERROR_M = 0.5
RENDER_SUSTAINED_FRAMES = 20


def render_error_action(error_m, bound_m, frames_over_before):
    """Return (action, frames_over): action is 'ok', 'warn' or 'abort'."""
    if not math.isfinite(error_m):
        return 'abort', frames_over_before + 1       # a non-finite error means the geometry is broken
    if not error_m > bound_m:
        return 'ok', 0
    over = frames_over_before + 1
    if error_m > RENDER_ABORT_ERROR_M or over >= RENDER_SUSTAINED_FRAMES:
        return 'abort', over
    return 'warn', over


CUBE = '/Engine/BasicShapes/Cube.Cube'
WHEEL = '/Engine/BasicShapes/Cylinder.Cylinder'


@dataclass(frozen=True)
class VisualGeometry:
    body_length_m: float = 12.5
    body_width_m: float = 2.5
    body_height_m: float = 2.5
    body_bottom_m: float = 1.2
    kingpin_to_body_front_m: float = 1.0
    kingpin_height_m: float = 1.2
    wheel_radius_m: float = .5
    wheel_track_m: float = 1.5
    max_render_hitch_error_m: float = .10
    placeholder: bool = True

    @classmethod
    def from_config(cls, config, parameters):
        if not config or config.get('enabled', False) is False:
            return None
        if config.get('enabled') is not True:
            raise ValueError('trailer_visual.enabled must be boolean')
        allowed = set(cls.__dataclass_fields__) | {'enabled'}
        if any(k not in allowed and not k.startswith('_') for k in config):
            raise ValueError('unknown trailer_visual key')
        g = cls(**{k: v for k, v in config.items() if k in cls.__dataclass_fields__})
        for key in cls.__dataclass_fields__:
            value = getattr(g, key)
            if key == 'placeholder':
                if type(value) is not bool:
                    raise ValueError('visual placeholder must be boolean')
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('invalid visual geometry: '+key)
        front = parameters.trailer.hitch_x_m + g.kingpin_to_body_front_m
        rear = front-g.body_length_m
        if g.kingpin_to_body_front_m >= g.body_length_m:
            raise ValueError('kingpin must be inside the visual body footprint')
        for axle in parameters.trailer.axles:
            if not rear+g.wheel_radius_m <= axle.x_m <= front-g.wheel_radius_m:
                raise ValueError('visual body does not cover trailer axle '+axle.name)
        # All meshes stay at native unit scale: SetTransform resets scale in 0.9.16.
        if not math.isclose(g.wheel_radius_m,.5,abs_tol=1e-9):
            raise ValueError('unit-cylinder placeholder wheels require radius 0.5 m; custom wheels need cooked assets')
        if min(g.body_length_m,g.body_width_m,g.body_height_m)<1:
            raise ValueError('unit-cube placeholder body dimensions must be at least 1 m')
        wheel_width = 1.
        if g.wheel_track_m+wheel_width > g.body_width_m+1e-5:
            raise ValueError('visual wheels extend beyond configured body width')
        if g.body_bottom_m < 2*g.wheel_radius_m:
            raise ValueError('visual body intersects the wheel envelope')
        if not g.body_bottom_m <= g.kingpin_height_m <= g.body_bottom_m+.3:
            raise ValueError('placeholder kingpin height must meet the body underside')
        if len(body_tiles(g)) > 192:
            raise ValueError('visual body requires too many cube pieces')
        return g


class GroundProfile:
    """Road height at the hitch plus a piecewise-linear profile along trailer local x."""

    def __init__(self, hitch_z, samples):
        self.z = hitch_z
        self.samples = sorted(samples)

    def at(self, x):
        s = self.samples
        if x <= s[0][0]:
            return s[0][1]
        for (x0, z0), (x1, z1) in zip(s, s[1:]):
            if x <= x1:
                return z0+(z1-z0)*(x-x0)/(x1-x0)
        return s[-1][1]


def axis_centers(length, side):
    count = max(1, math.ceil(length/side-1e-10))
    if count == 1:
        return (0.,)
    return tuple(-length/2+side/2+i*(length-side)/(count-1) for i in range(count))


def body_tiles(g):
    """Cubes cover precisely the requested box envelope; arbitrary sizes may overlap."""
    side = 1.
    return [(x, y, z, side) for x, y, z in itertools.product(
        axis_centers(g.body_length_m, side), axis_centers(g.body_width_m, side),
        axis_centers(g.body_height_m, side))]


def hitch_xy(body, hitch_x):
    x, y = _rotate(hitch_x, 0., body.yaw_rad)
    return body.x_m+x, body.y_m+y


def anchored_trailer(tractor, trailer_yaw, parameters):
    x, y = hitch_xy(tractor, parameters.tractor.hitch_x_m)
    hx, hy = _rotate(parameters.trailer.hitch_x_m, 0., trailer_yaw)
    return BodyState(x-hx, y-hy, trailer_yaw)


def mesh_origin(center_model_xy, z, yaw_model, bbox_center):
    """Convert model left-positive y to CARLA and compensate cooked mesh origin."""
    yaw = -yaw_model
    dx, dy = _rotate(bbox_center[0], bbox_center[1], yaw)
    return center_model_xy[0]-dx, -center_model_xy[1]-dy, z-bbox_center[2]


class TrailerVisual:
    def __init__(self, carla, client, world, vehicle, parameters, geometry, output):
        self.carla, self.client, self.world = carla, client, world
        self.vehicle, self.parameters, self.geometry = vehicle, parameters, geometry
        self.parts = []
        self.last = None
        self.frames = 0
        self.max_render_error = 0.
        self.max_piece_error = 0.
        self.render_warnings = 0
        self.render_frames_over = 0
        self.prepare_wall_s=0.
        self.stream = None
        g = geometry
        self.body_center_x = parameters.trailer.hitch_x_m+g.kingpin_to_body_front_m-g.body_length_m/2
        self.root_z = g.body_bottom_m+g.body_height_m/2
        self.metadata = {'enabled': True, 'placeholder': g.placeholder,
                         'collision_enabled': False, 'simulates_physics': False,
                         'ground_reference': 'OpenDRIVE waypoint height sampled along the trailer axis, linearly interpolated per piece',
                         'body_dimensions_m': [g.body_length_m, g.body_width_m, g.body_height_m],
                         'body_bottom_m': g.body_bottom_m,
                         'kingpin_height_m': g.kingpin_height_m,
                         'kingpin_to_body_front_m': g.kingpin_to_body_front_m,
                         'wheel_radius_m': g.wheel_radius_m, 'wheel_track_m': g.wheel_track_m,
                         'wheel_animation': False,
                         'sensor_timing': 'pre-tick constant-velocity prediction; post-tick error audited'}
        try:
            self.unit_bounds = {mesh:self._unit_bounds(mesh) for mesh in (CUBE,WHEEL)}
            front = parameters.trailer.hitch_x_m+g.kingpin_to_body_front_m
            for i, (x, y, z, side) in enumerate(body_tiles(g)):
                self._spawn('body_'+str(i), CUBE, side,
                            (front-g.body_length_m/2+x, y, g.body_bottom_m+g.body_height_m/2+z),
                            (side, side, side))
            for axle in parameters.trailer.axles:
                for sign in (-1., 1.):
                    self._spawn(axle.name+('_left' if sign > 0 else '_right'), WHEEL, 1.,
                                (axle.x_m, sign*g.wheel_track_m/2, g.wheel_radius_m),
                                (1.,1.,1.),roll_deg=90.)
            self.client.apply_batch_sync([], False)
            self.metadata['actor_ids'] = [p['actor'].id for p in self.parts]
            self.metadata['scale_preservation']='native unit-scale primitives only; no scaled or attached meshes'
            self.metadata['wheel_placeholder']='unit cylinder, 1 m diameter and 1 m axial width; no real tyre detail'
            self.metadata['mesh_unit_bounds']=self.unit_bounds
            self.metadata['pieces'] = [{k: v for k, v in p.items() if k != 'actor'} for p in self.parts]
            self.stream = (output/'visual_frames.csv').open('w', newline='')
            self.writer = None
        except BaseException:
            self.close()
            raise

    def _blueprint(self,mesh,scale):
        bp = self.world.get_blueprint_library().find('static.prop.mesh')
        for key, value in [('mesh_path', mesh), ('mass', '1'), ('scale', str(scale))]:
            bp.set_attribute(key, value)
        return bp

    def _unit_bounds(self,mesh):
        a=self.world.spawn_actor(self._blueprint(mesh,1.),self.carla.Transform(self.carla.Location(z=100)))
        try:
            a.set_simulate_physics(False);a.set_collisions(False)
            self.client.apply_batch_sync([],False)
            bb=a.bounding_box
            dims=tuple(2*getattr(bb.extent,k) for k in ('x','y','z'))
            center=tuple(getattr(bb.location,k) for k in ('x','y','z'))
            if not all(math.isfinite(v) for v in (*dims,*center)) or min(dims)<=0:
                raise ValueError('missing/invalid cooked mesh: '+mesh)
            return {'dimensions_m':dims,'center_m':center}
        finally:a.destroy()

    def _spawn(self, name, mesh, scale, local_center, dimensions,roll_deg=0.):
        center=tuple(scale*v for v in self.unit_bounds[mesh]['center_m'])
        a = self.world.spawn_actor(self._blueprint(mesh,scale),self.carla.Transform(self.carla.Location(z=100)))
        part = {'actor': a, 'name': name, 'mesh_path': mesh, 'scale': scale,
                'local_center_m': local_center, 'expected_dimensions_m': dimensions,'roll_deg':roll_deg}
        self.parts.append(part)
        # Positive initialization mass is only for Movable mobility. It is never
        # an additional physical trailer mass; both simulation and contacts are off.
        a.set_simulate_physics(False)
        a.set_collisions(False)
        self.client.apply_batch_sync([], False)
        bb = a.bounding_box
        measured = tuple(2*getattr(bb.extent, k) for k in ('x', 'y', 'z'))
        api_center = tuple(getattr(bb.location, k) for k in ('x', 'y', 'z'))
        if not all(math.isfinite(v) for v in (*measured, *api_center)):
            raise ValueError('visual mesh has nonfinite bounds: '+mesh)
        if max(abs(x-y) for x, y in zip(measured, dimensions)) > .002:
            raise ValueError('unexpected cooked mesh dimensions: '+str((mesh, measured, dimensions)))
        part['measured_dimensions_m'] = measured
        # The API's cached center is unscaled in this packaged build; use the
        # measured unit-mesh center times scale for real component geometry.
        part['api_cached_bbox_center_m'] = api_center
        part['bbox_center_m'] = center

    def ground_height(self, body):
        front = self.parameters.trailer.hitch_x_m+self.geometry.kingpin_to_body_front_m
        xs = sorted({front, front-self.geometry.body_length_m,
                     *(a.x_m for a in self.parameters.trailer.axles)})
        ref_z = self.vehicle.get_transform().location.z
        carla_map = self.world.get_map()
        samples = []
        for x in xs:
            dx, dy = _rotate(x, 0., body.yaw_rad)
            waypoint = carla_map.get_waypoint(self.carla.Location(
                x=body.x_m+dx, y=-(body.y_m+dy), z=ref_z))
            if waypoint is not None:
                samples.append((x, waypoint.transform.location.z))
        if not samples:
            raise ValueError('no road reference for placeholder trailer')
        hx, hy = hitch_xy(body, self.parameters.trailer.hitch_x_m)
        hitch_wp = carla_map.get_waypoint(self.carla.Location(x=hx, y=-hy, z=ref_z))
        if hitch_wp is None:
            raise ValueError('no road reference for placeholder trailer')
        return GroundProfile(hitch_wp.transform.location.z, samples)

    def place(self, body, ground, source_frame, target_frame):
        expected = []
        commands=[]
        for part in self.parts:
            x, y, z = part['local_center_m']
            dx, dy = _rotate(x, y, body.yaw_rad)
            center = (body.x_m+dx, body.y_m+dy)
            ground_z = ground.at(x)
            expected.append((center[0], -center[1], ground_z+z))
            origin=mesh_origin(center,ground_z+z,body.yaw_rad,part['bbox_center_m'])
            tr=self.carla.Transform(self.carla.Location(*origin),self.carla.Rotation(
                yaw=-math.degrees(body.yaw_rad),roll=part['roll_deg']))
            commands.append(self.carla.command.ApplyTransform(part['actor'].id,tr))
        responses = self.client.apply_batch_sync(commands, False)
        if any(r.has_error() for r in responses):
            raise RuntimeError('visual transform batch failed')
        hx,hy=hitch_xy(body,self.parameters.trailer.hitch_x_m)
        self.world.debug.draw_point(self.carla.Location(hx,-hy,ground.z+self.geometry.kingpin_height_m),
                                   size=.12,color=self.carla.Color(0,200,255),
                                   life_time=2*self.world.get_settings().fixed_delta_seconds,persistent_lines=False)
        self.last = {'body': body, 'ground_z': ground.z, 'source_frame': source_frame,
                     'target_frame': target_frame, 'centers': expected}

    def prepare(self, prediction, snapshot):
        started=time.perf_counter()
        body = anchored_trailer(prediction.tractor, prediction.trailer.yaw_rad, self.parameters)
        self.place(body, self.ground_height(body), snapshot.frame, snapshot.frame+1)
        self.prepare_wall_s=time.perf_counter()-started

    def after_tick(self, snapshot, tractor, trailer_yaw):
        """Audit the pose present in this sensor frame, then reconcile the display."""
        started=time.perf_counter()
        if self.last is None or self.last['target_frame'] != snapshot.frame:
            raise ValueError('visual audit missed its target frame')
        centers = []
        for part in self.parts:
            a = snapshot.find(part['actor'].id)
            if a is None:
                raise RuntimeError('owned visual actor missing from snapshot')
            matrix = a.get_transform().get_matrix()
            off = part['bbox_center_m']
            centers.append(tuple(matrix[i][3]+sum(matrix[i][j]*off[j] for j in range(3)) for i in range(3)))
        piece_error = max(math.dist(a, b) for a, b in zip(centers, self.last['centers']))
        actual_hitch = hitch_xy(tractor, self.parameters.tractor.hitch_x_m)
        # Recover the displayed hitch from the first body piece's actual pose,
        # independently of the state used to command the next transform batch.
        first=self.parts[0]
        tr=snapshot.find(first['actor'].id).get_transform()
        offset_x=self.parameters.trailer.hitch_x_m-first['local_center_m'][0]
        offset_y=first['local_center_m'][1]
        dx,dy=_rotate(offset_x,offset_y,math.radians(tr.rotation.yaw))
        marker=(centers[0][0]+dx,centers[0][1]+dy,0.)
        error = math.hypot(marker[0]-actual_hitch[0], marker[1]+actual_hitch[1])
        if piece_error > .005:
            raise ValueError('visual mesh failed to follow commanded transform')
        action, self.render_frames_over = render_error_action(
            error, self.geometry.max_render_hitch_error_m, self.render_frames_over)
        if action == 'abort':
            raise ValueError('render-time hitch prediction error exceeds bound: '+str(error)
                             +' (frames over the %.3f m bound in a row: %d)'
                             %(self.geometry.max_render_hitch_error_m, self.render_frames_over))
        if action == 'warn':
            self.render_warnings += 1
            if self.render_warnings == 1 or self.render_warnings % 50 == 0:
                logging.warning('render-time hitch error %.4f m over the %.3f m bound (warning %d; aborts above %.2f m '
                                'or after %d frames in a row)', error, self.geometry.max_render_hitch_error_m,
                                self.render_warnings, RENDER_ABORT_ERROR_M, RENDER_SUSTAINED_FRAMES)
        self.frames += 1
        self.max_render_error = max(self.max_render_error, error)
        self.max_piece_error = max(self.max_piece_error, piece_error)
        body = anchored_trailer(tractor, trailer_yaw, self.parameters)
        ground = self.ground_height(body)
        row = {'frame': snapshot.frame, 'source_frame': self.last['source_frame'],
               'render_hitch_error_m': error, 'piece_transform_error_m': piece_error,
               'native_hitch_x_m': actual_hitch[0], 'native_hitch_y_m': -actual_hitch[1],
               'render_hitch_x_m': marker[0], 'render_hitch_y_m': marker[1],
               'display_trailer_x_m': body.x_m, 'display_trailer_y_m': -body.y_m,
               'display_yaw_deg': -math.degrees(body.yaw_rad), 'ground_z_m': ground.z,
               'body_length_m': self.geometry.body_length_m,
               'body_width_m': self.geometry.body_width_m,
               'body_height_m': self.geometry.body_height_m,'prepare_wall_s':self.prepare_wall_s,
               'anchored_hitch_error_m': math.dist(hitch_xy(body, self.parameters.trailer.hitch_x_m), actual_hitch)}
        self.place(body, ground, snapshot.frame, snapshot.frame)
        row['after_tick_wall_s']=time.perf_counter()-started
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, fieldnames=row)
            self.writer.writeheader()
        self.writer.writerow(row)
        if self.frames % 10 == 0:
            self.stream.flush()
        self.metadata.update(frames=self.frames, max_render_hitch_error_m=self.max_render_error,
                             max_piece_transform_error_m=self.max_piece_error,
                             render_hitch_warnings=self.render_warnings)

    def follow_spectator(self, spectator):
        if self.last is None:
            return
        body = self.last['body']
        hx, hy = hitch_xy(body, self.parameters.trailer.hitch_x_m)
        dx, dy = _rotate(-16., 0., body.yaw_rad)   # straight behind the trailer axis, no sideways offset
        # Third-person spectator only: keep the camera below low bridge decks.
        # This does not alter main_cam, model input, H, or C calibration.
        eye = (hx+dx, -hy-dy, self.last['ground_z']+7.0)
        # Keep the framing centred on the vehicle's longitudinal axis while
        # aiming farther along its forward direction to reveal more road.
        target = (hx+6*math.cos(body.yaw_rad),
                  -hy-6*math.sin(body.yaw_rad),
                  self.last['ground_z']+1.2)
        delta = tuple(b-a for a, b in zip(eye, target))
        rotation = self.carla.Rotation(yaw=math.degrees(math.atan2(delta[1], delta[0])),
                                       pitch=math.degrees(math.atan2(delta[2], math.hypot(*delta[:2]))))
        spectator.set_transform(self.carla.Transform(self.carla.Location(*eye), rotation))

    def close(self):
        if self.stream:
            self.stream.close()
            self.stream = None
        errors = []
        for p in self.parts:
            try:
                p['actor'].destroy()
            except RuntimeError as error:
                errors.append(str(error))
        self.parts.clear()
        self.metadata['cleanup_errors'] = errors

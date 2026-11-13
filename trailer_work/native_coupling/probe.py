"""Measure force duration, impulse units and raw torque response on free bodies."""
import json
import math

from .private_server import set_step


def vec(carla, v):
    return carla.Vector3D(x=v[0], y=v[1], z=v[2])


def barrier(client):
    client.apply_batch_sync([], False)


def run_probe(carla, client, world, output):
    rows = []
    actors = []
    def cube():
        bp = world.get_blueprint_library().find('static.prop.mesh')
        bp.set_attribute('mesh_path', '/Engine/BasicShapes/Cube.Cube')
        bp.set_attribute('mass', '100')
        bp.set_attribute('scale', '1')
        actor = world.spawn_actor(bp, carla.Transform(carla.Location(z=80)))
        actors.append(actor)
        actor.set_enable_gravity(False)
        actor.set_collisions(False)
        barrier(client)
        world.tick()
        dims = tuple(2*getattr(actor.bounding_box.extent, k) for k in ('x','y','z'))
        if not all(math.isfinite(v) and v > .01 for v in dims):
            raise ValueError('cube mesh failed to load')
        return actor, dims

    try:
        for dt in (.01, .05, .1):
            set_step(world, dt)
            for mode in ('force_pulse', 'force_held', 'impulse', 'torque_pulse',
                         'batch_torque_pulse', 'angular_impulse'):
                actor, dims = cube()
                before_v = actor.get_velocity().x
                before_r = math.radians(actor.get_angular_velocity().z)
                series = []
                for tick in range(6):
                    if mode == 'force_held' or (mode == 'force_pulse' and tick == 0):
                        actor.add_force(vec(carla, (1000,0,0)))
                    if mode == 'impulse' and tick == 0:
                        responses=client.apply_batch_sync([carla.command.ApplyImpulse(actor.id,vec(carla,(10,0,0)))],False)
                        if any(r.has_error() for r in responses):raise RuntimeError('batch impulse failed')
                    if mode == 'torque_pulse' and tick == 0:
                        actor.add_torque(vec(carla, (0,0,100000)))
                    if mode == 'batch_torque_pulse' and tick == 0:
                        responses=client.apply_batch_sync([
                            carla.command.ApplyTorque(actor.id,vec(carla,(0,0,100000)))],False)
                        if any(r.has_error() for r in responses):
                            raise RuntimeError('batch torque request failed')
                    if mode == 'angular_impulse' and tick == 0:
                        responses=client.apply_batch_sync([carla.command.ApplyAngularImpulse(actor.id,vec(carla,(0,0,100000)))],False)
                        if any(r.has_error() for r in responses):raise RuntimeError('batch angular impulse failed')
                    barrier(client)
                    frame = world.tick()
                    snap = world.get_snapshot().find(actor.id)
                    series.append({'frame':frame, 'vx_mps':snap.get_velocity().x,
                                   'yaw_rate_radps':math.radians(snap.get_angular_velocity().z),
                                   'yaw_deg':snap.get_transform().rotation.yaw})
                inertia = 100*(dims[0]**2+dims[1]**2)/12
                if mode.startswith('force'):
                    count = 6 if mode == 'force_held' else 1
                    gain = (series[0]['vx_mps']-before_v)/(1000/100*dt)
                    endpoint_gain = (series[-1]['vx_mps']-before_v)/(count*1000/100*dt)
                elif mode == 'impulse':
                    gain = (series[0]['vx_mps']-before_v)/(.1)
                    endpoint_gain = None
                elif mode=='angular_impulse':
                    delta=series[0]['yaw_rate_radps']-before_r
                    gain=100000/(inertia*delta) if abs(delta)>1e-15 else None
                    endpoint_gain=None
                else:
                    alpha = (series[0]['yaw_rate_radps']-before_r)/dt
                    gain = 100000/(inertia*alpha) if abs(alpha)>1e-15 else None
                    endpoint_gain = None
                row = {'mode':mode,'dt_s':dt,'cube_dimensions_m':dims,
                       'assumed_mass_kg':100,'uniform_box_yaw_inertia_kg_m2':inertia,
                       'gain':gain,'endpoint_gain':endpoint_gain,'series':series}
                rows.append(row)
                print('probe', mode, dt, 'gain', gain, 'endpoint', endpoint_gain, flush=True)
                actor.destroy(); actors.remove(actor)
        force = [r for r in rows if r['mode'].startswith('force')]
        torque = [r['gain'] for r in rows if r['mode']=='batch_torque_pulse']
        direct_delta=[r['series'][0]['yaw_rate_radps'] for r in rows if r['mode']=='torque_pulse']
        force_ok = all(abs(r['gain']-1)<.04 and abs(r['endpoint_gain']-1)<.06 for r in force)
        impulse_ok = all(abs(r['gain']-1)<.04 for r in rows if r['mode']=='impulse')
        torque_ok = all(v is not None and math.isfinite(v) and v>0 for v in torque)
        torque_ok = torque_ok and max(torque)/min(torque)<1.06
        angular=[r['gain'] for r in rows if r['mode']=='angular_impulse']
        angular_ok=all(v is not None and math.isfinite(v) and v>0 for v in angular)
        angular_ok=angular_ok and max(angular)/min(angular)<1.01
        angular_ok=angular_ok and torque_ok and abs(sum(angular)/sum(torque)-1)<.01
        result = {'rows':rows, 'force_newtons_verified':force_ok,
                  'impulse_newton_seconds_verified':impulse_ok,
                  'torque_consistent_across_dt':torque_ok,
                  'raw_torque_units_per_nm':sum(torque)/len(torque) if torque_ok else None,
                  'raw_angular_impulse_units_per_nms':sum(angular)/len(angular) if angular_ok else None,
                  'angular_impulse_consistent_with_torque_conversion':angular_ok,
                  'torque_application_channel':'client.apply_batch_sync ApplyTorque; NOT actor.add_torque',
                  'actor_add_torque_delta_rate_by_dt':direct_delta,
                  'torque_calibration_assumption':'100 kg uniform box with measured mesh dimensions; no gravity/contact',
                  'passed':force_ok and impulse_ok and torque_ok and angular_ok}
        (output/'force_probe.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        return result
    finally:
        for a in actors:
            a.destroy()

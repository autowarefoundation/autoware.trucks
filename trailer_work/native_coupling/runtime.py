"""In-process trailer coupling for the scene's existing single tick owner."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import csv
import hashlib
import json
import logging
import math
from pathlib import Path

from planar_dynamics.model import Parameters
from .adapter import observation_from_snapshot,apply_wrench
from .com_calibration import measure_com
from .impulse_coupler import ImpulseTractorCoupler
from . import pin_load
from .private_server import set_step
from .probe import run_probe,barrier
from .readback import compare_physics
from .visual import TrailerVisual, VisualGeometry, anchored_trailer


def resolved_path(config_path,value):
    p=Path(value).expanduser()
    return (p if p.is_absolute() else Path(config_path).resolve().parent/p).resolve()


def controller_gains(options,dt):
    values=options.get('controller_gains_per_second')
    if values is None:return None
    fields=('speed_kp','speed_ki','speed_kd','accel_kp','accel_ki','accel_kd')
    if set(values)!=set(fields):raise ValueError('controller_gains_per_second requires six PID fields')
    result={}
    for key,value in values.items():
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError('invalid controller gain: '+key)
        # Native controller accumulates the entire PID output once per frame;
        # multiply the whole output by dt through all six gains. The native PID
        # still integrates its internal error using dt in the usual way.
        result[key]=value*dt
    return result


def forward_speed_limit(options):
    """Actual-speed abort threshold, separate from the controller target cap."""
    value=options.get('max_forward_speed_mps',4.5)
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
        raise ValueError('max_forward_speed_mps must be finite and positive')
    return float(value)


def configured_manual_gear(options):
    first=options.get('manual_first_gear',False)
    if type(first) is not bool:raise ValueError('manual_first_gear must be boolean')
    gear=options.get('manual_forward_gear')
    if gear is None:return 1 if first else None
    if first:raise ValueError('choose manual_first_gear or manual_forward_gear, not both')
    if type(gear) is not int or gear<1:raise ValueError('manual_forward_gear must be a positive integer')
    return gear


class TrailerRuntime:
    def __init__(self,carla,client,world,config,config_path,apply_physics):
        self.carla=carla;self.client=client;self.world=world;self.vehicle=None
        self.options=config['trailer_dynamics'];self.closed=False;self.writer=None;self.stream=None
        self.pin=None;self.torque_units=None
        self.parameter_path=resolved_path(config_path,self.options['parameters_file'])
        self.parameters=Parameters.load(self.parameter_path)
        self.visual_geometry=VisualGeometry.from_config(config.get('trailer_visual',{}),self.parameters)
        self.visual=None
        if not math.isclose(self.parameters.tractor.mass_kg,float(config['physics']['mass']),rel_tol=1e-5):
            raise ValueError('tractor.mass_kg must equal native tractor mass; do not combine trailer mass')
        self.dt=world.get_settings().fixed_delta_seconds
        if not self.dt or not 0<self.dt<=.1:raise ValueError('trailer requires synchronous dt <= 0.1 s')
        self.gains=controller_gains(self.options,self.dt)
        self.manual_gear=configured_manual_gear(self.options)
        self.manual_first=self.manual_gear==1
        self.max_forward_speed=forward_speed_limit(self.options)
        output=resolved_path(config_path,self.options['output_directory'])
        output.mkdir(parents=True,exist_ok=True)
        self.output=output/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        self.output.mkdir(exist_ok=False)
        self.config=config;self.frames=0;self.last_step=None
        self.metadata={'status':'calibrating','parameters_file':str(self.parameter_path),
            'parameters_sha256':hashlib.sha256(self.parameter_path.read_bytes()).hexdigest(),
            'placeholder':self.parameters.placeholder,'dt_s':self.dt,
            'algorithm':'momentum_projection','manual_first_gear':self.manual_first,
            'manual_forward_gear':self.manual_gear,
            'max_forward_speed_mps':self.max_forward_speed,
            'native_ackermann_settings':self.gains,'vertical_kingpin_load_applied':False,
            'trailer_appearance_or_collision':False,'real_vehicle_validated':False}
        self._metadata()
        saved=world.get_settings();air=None
        try:
            calibration=run_probe(carla,client,world,self.output)
            if not calibration['passed']:raise ValueError('native impulse/torque unit calibration failed')
            self.units=calibration['raw_angular_impulse_units_per_nms']
            set_step(world,.01)
            bp=world.get_blueprint_library().find(config['type'])
            bp.set_attribute('role_name','trailer_startup_calibration')
            bp.set_attribute('ros_name','trailer_startup_calibration')
            air=world.spawn_actor(bp,carla.Transform(carla.Location(z=100)))
            air.apply_control(carla.VehicleControl(manual_gear_shift=True,gear=0))
            barrier(client);world.tick();world.tick()
            apply_physics(air,config['physics']);barrier(client);world.tick()
            # Applying vehicle physics recreates native components; disable
            # gravity/contact only after that rebuild, as in the measured fixture.
            air.set_enable_gravity(False);air.set_collisions(False)
            barrier(client)
            for _ in range(10):world.tick()
            checked=compare_physics(air.get_physics_control(),config['physics'])
            if checked['blocking_mismatches']:raise ValueError('calibration vehicle physics readback mismatch')
            self.metadata['calibration_physics_readback']=checked
            air.set_target_angular_velocity(carla.Vector3D());barrier(client);world.tick()
            before=math.radians(air.get_angular_velocity().z)
            nm=10000.
            responses=client.apply_batch_sync([carla.command.ApplyTorque(air.id,carla.Vector3D(z=nm*calibration['raw_torque_units_per_nm']))],False)
            if any(r.has_error() for r in responses):raise RuntimeError('inertia calibration torque failed')
            world.tick();after=math.radians(air.get_angular_velocity().z)
            inertia=nm/((after-before)/.01)
            logging.info('Trailer startup measured native yaw inertia: %.6f',inertia)
            if not math.isfinite(inertia) or not 1000<inertia<1e7:raise ValueError('invalid measured yaw inertia')
            com=measure_com(carla,client,world,air,calibration['raw_torque_units_per_nm'])
            self.offset=tuple(com['actor_to_com_local_m'])
            if abs(self.offset[1])>.01:raise ValueError('lateral COM offset outside planar implementation')
            body=replace(self.parameters.tractor,yaw_inertia_kg_m2=inertia)
            geometry=self.options.get('tractor_geometry_frame','com')
            if geometry=='actor':
                body=replace(body,hitch_x_m=body.hitch_x_m-self.offset[0],
                    axles=tuple(replace(a,x_m=a.x_m-self.offset[0]) for a in body.axles))
            elif geometry!='com':raise ValueError('tractor_geometry_frame must be actor or com')
            self.parameters=replace(self.parameters,tractor=body)
            self.coupler=ImpulseTractorCoupler(self.parameters)
            self.torque_units=calibration['raw_torque_units_per_nm']
            pin_options=pin_load.parse_options(self.options)
            if pin_options is not None:
                load_n=pin_load.hitch_load_n(self.parameters)
                measured=pin_load.calibrate(carla,client,world,self.dt,self.torque_units)
                arm=self.parameters.tractor.hitch_x_m
                self.pin=dict(pin_options,load_n=load_n,hitch_x_from_com_m=arm,
                              pitch_sign=measured['pitch_sign'],checked=False)
                self.metadata.update(vertical_kingpin_load_applied=True,vertical_pin_load=dict(
                    pin_options,load_n=load_n,hitch_x_from_com_m=arm,nose_up_moment_nm=load_n*(-arm),
                    approximation='static: held force at the COM plus a pitch couple about the tractor lateral axis; '
                                  'no load transfer, roll or slope term',
                    pitch_torque_magnitude_verified=False,**measured))
                logging.info('Kingpin vertical load ENABLED: %.0f N, arm %.3f m, pitch sign %+.0f, force gain %.3f',
                             load_n,arm,measured['pitch_sign'],measured['force_gain'])
            self.metadata.update(actual_com=com,native_yaw_inertia_kg_m2=inertia,status='prepared')
            (self.output/'parameters_input.json').write_bytes(self.parameter_path.read_bytes())
            (self.output/'rig_input.json').write_text(json.dumps(config,indent=2,ensure_ascii=False))
            (self.output/'effective_parameters.json').write_text(json.dumps(asdict(self.parameters),indent=2))
            self._metadata()
        except BaseException as error:
            self.metadata.update(status='startup_failed',error=str(error));self._metadata();raise
        finally:
            if air is not None:air.destroy()
            world.apply_settings(saved);world.tick()

    def _metadata(self):
        pending=self.output/'status.json.pending'
        pending.write_text(json.dumps(self.metadata,indent=2,ensure_ascii=False))
        pending.replace(self.output/'status.json')

    def bind(self,vehicle):
        self.vehicle=vehicle
        checked=compare_physics(vehicle.get_physics_control(),self.config['physics'])
        if checked['blocking_mismatches']:raise ValueError('hero physics readback mismatch')
        self.metadata['hero_physics_readback']=checked
        if self.gains:
            vehicle.apply_ackermann_controller_settings(self.carla.AckermannControllerSettings(**self.gains))
        if self.manual_gear is not None:
            if self.manual_gear>len(vehicle.get_physics_control().forward_gears):
                raise ValueError('manual_forward_gear exceeds native forward gear count')
            responses=self.client.apply_batch_sync([self.carla.command.ApplyVehicleControl(
                vehicle.id,self.carla.VehicleControl(brake=1.,manual_gear_shift=True,gear=self.manual_gear))],False)
            if any(r.has_error() for r in responses):raise RuntimeError('manual forward gear initialization failed')
        barrier(self.client)
        if self.manual_gear is not None:
            # Keep the fixed gear but release the initialization brake before
            # native Ackermann becomes the longitudinal controller.  Without
            # this handoff, CARLA continues to hold the vehicle at brake=1
            # even while it receives a positive Ackermann speed target.
            responses=self.client.apply_batch_sync([self.carla.command.ApplyVehicleControl(
                vehicle.id,self.carla.VehicleControl(brake=0.,manual_gear_shift=True,gear=self.manual_gear))],False)
            if any(r.has_error() for r in responses):raise RuntimeError('manual forward gear brake release failed')
            barrier(self.client)
        if self.gains:
            got=vehicle.get_ackermann_controller_settings()
            if any(not math.isclose(getattr(got,k),v,rel_tol=1e-5,abs_tol=1e-6) for k,v in self.gains.items()):
                raise ValueError('native Ackermann gains did not read back')
        self.metadata.update(status='active',hero_actor_id=vehicle.id)
        if self.visual_geometry is not None:
            try:
                self.visual=TrailerVisual(self.carla,self.client,self.world,vehicle,self.parameters,
                                          self.visual_geometry,self.output)
                snapshot=self.world.get_snapshot()
                obs=observation_from_snapshot(snapshot,vehicle.id,com_offset_m=self.offset)
                body=anchored_trailer(obs.tractor,obs.tractor.yaw_rad,self.parameters)
                self.visual.place(body,self.visual.ground_height(body),snapshot.frame,snapshot.frame)
                self.metadata.update(trailer_visual=self.visual.metadata,
                                     trailer_appearance_or_collision=True,
                                     trailer_collision_enabled=False)
            except BaseException as error:
                if self.visual:self.visual.close()
                self.metadata.update(status='startup_failed',error=str(error));self._metadata();raise
        self._metadata()
        self.stream=(self.output/'frames.csv').open('w',newline='')
        if self.parameters.placeholder:logging.warning('Trailer is ACTIVE with placeholder parameters, not real-vehicle calibration')
        logging.info('Trailer dynamics ACTIVE: parameters=%s mass=%.1fkg log=%s',self.parameter_path,self.parameters.trailer.mass_kg,self.output)

    def before_tick(self):
        if self.closed or self.vehicle is None:raise RuntimeError('trailer runtime not bound')
        snapshot=self.world.get_snapshot()
        try:
            obs=observation_from_snapshot(snapshot,self.vehicle.id,com_offset_m=self.offset)
            if not -.3<=obs.tractor.longitudinal_speed_mps<=self.max_forward_speed:
                raise ValueError('trailer speed outside [-0.3, %.3f] m/s: %.3f'
                                 %(self.max_forward_speed,obs.tractor.longitudinal_speed_mps))
            control=self.vehicle.get_control()
            # The native Ackermann controller creates this pedal in its previous
            # physics tick. Trailer service brake follows it with one-tick delay.
            trailer_brake=control.brake
            result=self.coupler.advance(obs,self.dt,trailer_brake)
            apply_wrench(self.carla,self.client,self.vehicle.id,result,self.units)
            body=snapshot.find(self.vehicle.id).get_transform()
            pin_ramp=self._apply_pin(body,obs.tractor.longitudinal_speed_mps)
            if self.visual is not None:self.visual.prepare(result.prediction,snapshot)
            self.last_step=result;self.frames+=1
            row={'frame':snapshot.frame,'time_s':obs.time_s,'speed_mps':obs.tractor.longitudinal_speed_mps,
                 'trailer_mass_kg':self.parameters.trailer.mass_kg,'trailer_brake':trailer_brake,
                 'native_gear':control.gear,'native_throttle':control.throttle,'native_brake':control.brake,
                 'hitch_fx_n':result.force_on_tractor_n[0],'hitch_fy_n':result.force_on_tractor_n[1],
                 'hitch_moment_nm':result.moment_on_tractor_nm,'projection_energy_j':result.projection_energy_j,
                 'position_correction_m':result.reconciliation_position_m,
                 'velocity_correction_mps':result.reconciliation_velocity_mps,
                 'trailer_predicted_x_m':result.prediction.trailer.x_m,
                 'trailer_predicted_y_m':result.prediction.trailer.y_m,
                 'trailer_predicted_yaw_rad':result.prediction.trailer.yaw_rad,
                 'articulation_predicted_rad':result.prediction.articulation_rad,
                 'pin_ramp':pin_ramp,'actor_z_m':body.location.z,
                 'pitch_deg':body.rotation.pitch,'roll_deg':body.rotation.roll}
            if self.writer is None:
                self.writer=csv.DictWriter(self.stream,fieldnames=row);self.writer.writeheader()
            self.writer.writerow(row)
            if self.frames%10==0:
                self.stream.flush();self.metadata.update(frames=self.frames,last_frame=snapshot.frame,
                    last_trailer_mass_kg=self.parameters.trailer.mass_kg);self._metadata()
        except BaseException as error:
            self.metadata.update(status='failed',error=str(error),frames=self.frames);self._metadata();raise

    def _apply_pin(self,transform,speed):
        pin=self.pin
        if pin is None:return 0.
        elapsed=self.frames*self.dt
        ramp=pin_load.ramp_factor(elapsed,pin['ramp_s'])
        right=transform.get_right_vector()
        force,torque,_=pin_load.wrench(pin['load_n'],pin['hitch_x_from_com_m'],ramp,pin['pitch_sign'],
                                       self.torque_units,(right.x,right.y,right.z))
        responses=self.client.apply_batch_sync([
            self.carla.command.ApplyForce(self.vehicle.id,self.carla.Vector3D(*force)),
            self.carla.command.ApplyTorque(self.vehicle.id,self.carla.Vector3D(*torque))],False)
        for response in responses:
            if response.has_error():raise RuntimeError(response.error)
        if pin['static_check'] and not pin['checked'] and elapsed>=pin['ramp_s']+pin['settle_s']:
            pin['checked']=True
            pitch,roll=transform.rotation.pitch,transform.rotation.roll
            performed=speed<.3
            self.metadata['vertical_pin_static_check']={'performed':performed,'speed_mps':speed,'pitch_deg':pitch,
                'roll_deg':roll,'actor_z_m':transform.location.z,'checked_at_s':elapsed}
            logging.info('Kingpin load static check: performed=%s pitch=%.2f roll=%.2f z=%.3f',
                         performed,pitch,roll,transform.location.z)
            if performed and (abs(pitch)>pin['max_pitch_deg'] or abs(roll)>pin['max_pitch_deg']):
                raise ValueError('kingpin vertical load static check failed: pitch %.2f / roll %.2f deg exceed %.1f deg'
                                 %(pitch,roll,pin['max_pitch_deg']))
        return ramp

    def after_tick(self,frame):
        if self.visual is None:return
        try:
            snapshot=self.world.get_snapshot()
            if snapshot.frame!=frame:raise ValueError('visual after_tick frame mismatch')
            obs=observation_from_snapshot(snapshot,self.vehicle.id,com_offset_m=self.offset)
            self.visual.after_tick(snapshot,obs.tractor,self.last_step.prediction.trailer.yaw_rad)
            if self.frames%10==0:
                self.metadata['trailer_visual']=self.visual.metadata;self._metadata()
        except BaseException as error:
            self.metadata.update(status='failed',error=str(error),frames=self.frames);self._metadata();raise

    def close(self):
        if self.closed:return
        self.closed=True
        if self.visual is not None:
            self.visual.close();self.metadata['trailer_visual']=self.visual.metadata
        if self.stream:self.stream.close()
        if self.metadata['status'] not in ('failed','startup_failed'):
            self.metadata.update(status='closed',frames=self.frames)
        self._metadata()

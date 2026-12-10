"""CARLA coordinate and calibrated wrench conversions, with no carla import."""
import math

from planar_dynamics.model import BodyState
from .coupler import Observation


def observation_from_snapshot(snapshot, actor_id, *, com_offset_m=(0.,0.,0.), max_pitch_deg=5.):
    actor = snapshot.find(actor_id)
    if actor is None:
        raise RuntimeError('owned tractor missing from snapshot')
    transform = actor.get_transform()
    rotation = transform.rotation
    if not all(math.isfinite(v) for v in (rotation.pitch,rotation.roll)):
        raise ValueError('non-finite native roll/pitch')
    if abs(rotation.pitch)>max_pitch_deg or abs(rotation.roll)>5:
        raise ValueError('native tractor left the near-level planar experimental domain')
    v = actor.get_velocity()
    a = actor.get_acceleration()
    r = actor.get_angular_velocity()
    if any(com_offset_m):
        matrix=transform.get_matrix()
        position=tuple(matrix[j][3]+sum(matrix[j][k]*com_offset_m[k] for k in range(3)) for j in range(3))
        # Yaw derivative of the forward vector, including pitch/roll kinematics.
        forward=tuple(matrix[j][0] for j in range(3))
        omega=tuple(math.radians(getattr(r,k,0.)) for k in ('x','y','z'))
        dx=omega[1]*forward[2]-omega[2]*forward[1]
        dy=omega[2]*forward[0]-omega[0]*forward[2]
        yaw_rate=(forward[0]*dy-forward[1]*dx)/(forward[0]**2+forward[1]**2)
    else:
        position=(transform.location.x,transform.location.y,0.)
        yaw_rate=math.radians(r.z)
    t = BodyState(position[0],-position[1],-math.radians(rotation.yaw),v.x,-v.y,-yaw_rate)
    return Observation(snapshot.timestamp.elapsed_seconds,snapshot.frame,t,(a.x,-a.y,0.))


def world_wrench(force_model_n, moment_model_nm, raw_torque_units_per_nm):
    if not math.isfinite(raw_torque_units_per_nm) or raw_torque_units_per_nm<=0:
        raise ValueError('torque calibration is required')
    values=(*force_model_n,moment_model_nm)
    if len(force_model_n)!=2 or not all(math.isfinite(v) for v in values):
        raise ValueError('invalid planar wrench')
    return ((force_model_n[0],-force_model_n[1],0.),
            (0.,0.,-moment_model_nm*raw_torque_units_per_nm))


def apply_wrench(carla, client, actor_id, step, calibration):
    if not step.feedback_enabled:
        return
    if hasattr(step,'linear_impulse_on_tractor_ns'):
        impulse,angular=world_wrench(step.linear_impulse_on_tractor_ns,
                                    step.angular_impulse_on_tractor_nms,calibration)
        commands=[carla.command.ApplyImpulse(actor_id,carla.Vector3D(*impulse)),
                  carla.command.ApplyAngularImpulse(actor_id,carla.Vector3D(*angular))]
        for response in client.apply_batch_sync(commands,False):
            if response.has_error():raise RuntimeError(response.error)
        return
    force,torque=world_wrench(step.force_on_tractor_n,step.moment_on_tractor_nm,calibration)
    # 0.9.16 Simulator::AddActorTorque erroneously routes actor.add_torque to
    # AddActorAngularImpulse. The batch command dispatches the actual torque RPC.
    commands=[carla.command.ApplyForce(actor_id,carla.Vector3D(*force)),
              carla.command.ApplyTorque(actor_id,carla.Vector3D(*torque))]
    for response in client.apply_batch_sync(commands,False):
        if response.has_error():
            raise RuntimeError(response.error)

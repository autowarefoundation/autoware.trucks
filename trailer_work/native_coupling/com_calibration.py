"""Infer actual rigid-body COM offset from pure rotations with zero COM velocity.

PhysicsControl.center_of_mass is the native BodyInstance COMNudge, not a measured
world COM. The fit uses p_i + R_i*c = constant, with diverse rotations, and reports
its residual. Only the owned free-air native tractor is used for this experiment.
"""
import math


def solve3(a,b):
    m=[list(row)+[value] for row,value in zip(a,b)]
    for k in range(3):
        pivot=max(range(k,3),key=lambda i:abs(m[i][k]))
        m[k],m[pivot]=m[pivot],m[k]
        if abs(m[k][k])<1e-10:
            raise ValueError('COM rotations do not identify all three components')
        scale=m[k][k]
        m[k]=[v/scale for v in m[k]]
        for j in range(3):
            if j!=k:
                scale=m[j][k]
                m[j]=[x-scale*y for x,y in zip(m[j],m[k])]
    return tuple(m[i][3] for i in range(3))


def fit_com(transforms):
    if len(transforms)<4:raise ValueError('not enough COM observations')
    ref=transforms[0]
    rows=[];rhs=[]
    for matrix in transforms[1:]:
        for j in range(3):
            rows.append(tuple(matrix[j][k]-ref[j][k] for k in range(3)))
            rhs.append(ref[j][3]-matrix[j][3])
    normal=[[sum(row[i]*row[j] for row in rows) for j in range(3)] for i in range(3)]
    target=[sum(row[i]*value for row,value in zip(rows,rhs)) for i in range(3)]
    offset=solve3(normal,target)
    positions=[tuple(matrix[j][3]+sum(matrix[j][k]*offset[k] for k in range(3))
                     for j in range(3)) for matrix in transforms]
    mean=tuple(sum(p[j] for p in positions)/len(positions) for j in range(3))
    errors=[math.dist(p,mean) for p in positions]
    if not all(math.isfinite(v) for v in (*offset,*errors)):
        raise ValueError('non-finite COM fit')
    return {'actor_to_com_local_m':offset,'max_residual_m':max(errors),
            'rms_residual_m':math.sqrt(sum(e*e for e in errors)/len(errors)),
            'samples':len(transforms)}


def measure_com(carla,client,world,vehicle,raw_torque_units_per_nm):
    vehicle.set_target_velocity(carla.Vector3D())
    vehicle.set_target_angular_velocity(carla.Vector3D())
    client.apply_batch_sync([],False)
    for _ in range(3):world.tick()
    transforms=[vehicle.get_transform().get_matrix()]
    peak_velocity=0.
    for axis in ('z','y'):
        for _ in range(60):
            torque=carla.Vector3D(**{axis:50000.*raw_torque_units_per_nm})
            responses=client.apply_batch_sync([carla.command.ApplyTorque(vehicle.id,torque)],False)
            if any(r.has_error() for r in responses):raise RuntimeError('COM torque probe failed')
            world.tick()
            snap=world.get_snapshot().find(vehicle.id)
            transforms.append(snap.get_transform().get_matrix())
            v=snap.get_velocity()
            peak_velocity=max(peak_velocity,math.sqrt(v.x*v.x+v.y*v.y+v.z*v.z))
    result=fit_com(transforms)
    result['peak_reported_linear_speed_mps']=peak_velocity
    result['physics_control_com_nudge_m']={k:getattr(vehicle.get_physics_control().center_of_mass,k)
                                          for k in ('x','y','z')}
    if result['max_residual_m']>.005 or peak_velocity>.001 or math.dist(result['actor_to_com_local_m'],(0,0,0))>10:
        raise ValueError('COM fit not accepted: '+str(result))
    return result

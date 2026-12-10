"""Momentum-conserving velocity projection, split from native contact solving.

At each observed boundary, a bilateral inelastic kingpin impulse is solved from
the measured tractor and independently integrated trailer velocities. The same
impulse is applied to both bodies with opposite signs. No native free-force
estimate and no unpaired trailer velocity reset are used. The projection cannot
increase total planar kinetic energy at fixed positions. Position anchoring,
split integration and the native contact solver still introduce O(dt) errors;
this is a discrete planar approximation, not a native 3D joint.
"""
from dataclasses import dataclass,replace
import math

from planar_dynamics.model import BodyState,Controls,Model,State,_rotate,_dot,wrap_pi
from .coupler import NativeTractorCoupler


@dataclass(frozen=True)
class ImpulseStep:
    prediction: State
    force_on_tractor_n: tuple
    moment_on_tractor_nm: float
    linear_impulse_on_tractor_ns: tuple
    angular_impulse_on_tractor_nms: float
    projection_energy_j: float
    native_free_acceleration: tuple
    reconciliation_position_m: float
    reconciliation_velocity_mps: float
    reconciliation_energy_j: float
    observed_time_s: float
    observed_frame: int
    feedback_enabled: bool


class ImpulseTractorCoupler:
    def __init__(self,parameters,*,max_force_n=200000.,max_moment_nm=250000.,
                 max_position_correction_m=.5,max_velocity_correction_mps=2.):
        self.model=Model(parameters);self.parameters=parameters
        self.previous=None;self.prediction=None
        self.max_force_n=max_force_n;self.max_moment_nm=max_moment_nm
        self.max_position_correction_m=max_position_correction_m
        self.max_velocity_correction_mps=max_velocity_correction_mps
        for x in (max_force_n,max_moment_nm,max_position_correction_m,max_velocity_correction_mps):
            if not math.isfinite(x) or x<=0:raise ValueError('coupling bounds must be positive')

    def _free_trailer(self,state,controls,dt):
        z=self.model._pack(state)
        n=max(1,math.ceil(dt/self.parameters.max_substep_s));h=dt/n
        def derivative(v):
            force,_=self.model._forces(v,controls)
            return (*v[6:12],0.,0.,0.,*(force[i]*self.model.inverse_mass[i] for i in range(3,6)),0.)
        for _ in range(n):
            k1=derivative(z)
            k2=derivative(tuple(a+h*b/2 for a,b in zip(z,k1)))
            k3=derivative(tuple(a+h*b/2 for a,b in zip(z,k2)))
            k4=derivative(tuple(a+h*b for a,b in zip(z,k3)))
            z=tuple(a+h*(b+2*c+2*d+e)/6 for a,b,c,d,e in zip(z,k1,k2,k3,k4))
        if not all(math.isfinite(x) for x in z):raise ValueError('nonfinite split prediction')
        if abs(wrap_pi(z[2]-z[5]))>=self.parameters.max_articulation_rad:
            raise ValueError('articulation limit reached; no body contact model')
        return self.model._unpack(state.time_s+dt,z)

    def advance(self,observation,dt_s,trailer_brake=0.,*,feedback_enabled=True):
        NativeTractorCoupler._validate_observation(observation)
        if not isinstance(feedback_enabled,bool):raise ValueError('feedback_enabled must be boolean')
        if isinstance(dt_s,bool) or not math.isfinite(dt_s) or not 0<dt_s<=.1:
            raise ValueError('coupling dt must be in (0, 0.1]')
        controls=Controls(trailer_brake=trailer_brake)
        if self.previous is not None:
            elapsed=observation.time_s-self.previous.time_s
            if observation.frame!=self.previous.frame+1 or not math.isclose(elapsed,self.prediction.time_s-self.previous.time_s,abs_tol=1e-5):
                raise ValueError('missing/duplicate/out-of-order native frame or time')
        tractor=observation.tractor
        h1=_rotate(self.parameters.tractor.hitch_x_m,0.,tractor.yaw_rad)
        prior=self.prediction.trailer if self.prediction is not None else BodyState(yaw_rad=tractor.yaw_rad)
        h2=_rotate(self.parameters.trailer.hitch_x_m,0.,prior.yaw_rad)
        trailer=replace(prior,x_m=tractor.x_m+h1[0]-h2[0],y_m=tractor.y_m+h1[1]-h2[1])
        pos=math.hypot(trailer.x_m-prior.x_m,trailer.y_m-prior.y_m) if self.previous else 0.
        if self.previous is None:
            trailer=replace(trailer,vx_mps=tractor.vx_mps-tractor.yaw_rate_radps*h1[1]+prior.yaw_rate_radps*h2[1],
                            vy_mps=tractor.vy_mps+tractor.yaw_rate_radps*h1[0]-prior.yaw_rate_radps*h2[0])
        z=self.model._pack(State(observation.time_s,tractor,trailer))
        j,_,_=self.model._constraint(z)
        relative=tuple(_dot(row,z[6:12]) for row in j)
        impulse=self.model._constraint_solve(j,tuple(-v for v in relative))
        delta=tuple(self.model.inverse_mass[i]*(j[0][i]*impulse[0]+j[1][i]*impulse[1]) for i in range(6))
        velocities=tuple(z[6+i]+delta[i] for i in range(6))
        energy=.5*sum(m*(v*v-u*u) for m,v,u in zip(self.model.mass,velocities,z[6:12]))
        if energy>1e-7*max(1.,sum(m*u*u for m,u in zip(self.model.mass,z[6:12]))):
            raise ArithmeticError('constraint projection added kinetic energy')
        moment=h1[0]*impulse[1]-h1[1]*impulse[0]
        correction=math.hypot(delta[3],delta[4])
        if pos>self.max_position_correction_m or correction>self.max_velocity_correction_mps:
            raise ValueError('split reconciliation too large')
        if feedback_enabled and (math.hypot(*impulse)/dt_s>self.max_force_n or abs(moment)/dt_s>self.max_moment_nm):
            raise ValueError('hitch impulse exceeds experimental force/moment bounds')
        projected=self.model._unpack(observation.time_s,(*z[:6],*velocities,z[12]))
        # The measured tractor is never teleported or assigned a target velocity.
        prediction=self._free_trailer(projected,controls,dt_s)
        result=ImpulseStep(prediction,tuple(v/dt_s for v in impulse),moment/dt_s,
                           impulse,moment,energy,(0.,0.,0.),pos,correction,0.,
                           observation.time_s,observation.frame,feedback_enabled)
        self.previous=observation;self.prediction=prediction
        return result

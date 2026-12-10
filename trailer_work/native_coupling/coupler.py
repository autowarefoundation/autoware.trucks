"""Predictive partitioned planar coupling to a native tractor.

The native engine is the sole owner of the real tractor state. A short prediction
uses observed native acceleration with last interval's feedback subtracted; it
does NOT substitute the offline engine, tyres or steering for the native tractor.
Only the predicted hitch wrench is fed back. At each observation the trailer is
reconciled to the actual hitch and every position/velocity/energy correction is
reported. This boundary reconciliation and lagged force prediction are explicit
co-simulation approximations, not an exact continuous joint or a passivity proof.
"""
from dataclasses import dataclass
import math

from planar_dynamics.model import BodyState, Controls, Model, State, _rotate


@dataclass(frozen=True)
class Observation:
    time_s: float
    frame: int
    tractor: BodyState
    bootstrap_acceleration: tuple = (0., 0., 0.)


@dataclass(frozen=True)
class CouplingStep:
    prediction: State
    force_on_tractor_n: tuple
    moment_on_tractor_nm: float
    native_free_acceleration: tuple
    reconciliation_position_m: float
    reconciliation_velocity_mps: float
    reconciliation_energy_j: float
    observed_time_s: float
    observed_frame: int
    feedback_enabled: bool


class NativePrediction(Model):
    def __init__(self, parameters):
        super().__init__(parameters)
        self.native_free_acceleration = (0., 0., 0.)

    def _forces(self, z, controls):
        # Only the trailer slice is used; no offline tractor force reaches CARLA.
        force, axes = super()._forces(z, controls)
        t = self.parameters.tractor
        a = self.native_free_acceleration
        return (t.mass_kg*a[0], t.mass_kg*a[1], t.yaw_inertia_kg_m2*a[2],
                *force[3:]), tuple(axis for axis in axes if axis.body == 'trailer')

    def predict(self, state, controls, dt, native_free_acceleration):
        self._validate_state(state)
        self.native_free_acceleration = native_free_acceleration
        z = self._pack(state)
        n = max(1, math.ceil(dt/self.parameters.max_substep_s))
        h = dt/n
        impulse = [0., 0., 0.]

        def stage(values):
            e = self._evaluate(values, controls)
            # The native steering state is not integrated by this model.
            derivative = (*values[6:12], *e.acceleration, 0.)
            fx, fy = e.hitch_force_on_tractor_n
            hx, hy = _rotate(self.parameters.tractor.hitch_x_m, 0., values[2])
            return derivative, (fx, fy, hx*fy-hy*fx)

        for _ in range(n):
            k1, w1 = stage(z)
            k2, w2 = stage(tuple(a+h*b/2 for a,b in zip(z,k1)))
            k3, w3 = stage(tuple(a+h*b/2 for a,b in zip(z,k2)))
            k4, w4 = stage(tuple(a+h*b for a,b in zip(z,k3)))
            z = self._project(tuple(a+h*(b+2*c+2*d+e)/6
                                    for a,b,c,d,e in zip(z,k1,k2,k3,k4)))
            for j in range(3):
                impulse[j] += h*(w1[j]+2*w2[j]+2*w3[j]+w4[j])/6
        result = self._unpack(state.time_s+dt, z)
        self._validate_state(result)
        return result, tuple(v/dt for v in impulse)


class NativeTractorCoupler:
    def __init__(self, parameters, *, max_force_n=200000., max_moment_nm=250000.,
                 max_position_correction_m=.5, max_velocity_correction_mps=2.):
        self.model = NativePrediction(parameters)
        self.parameters = parameters
        self.max_force_n = max_force_n
        self.max_moment_nm = max_moment_nm
        self.max_position_correction_m = max_position_correction_m
        self.max_velocity_correction_mps = max_velocity_correction_mps
        for value in (max_force_n,max_moment_nm,max_position_correction_m,max_velocity_correction_mps):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('coupling bounds must be finite and positive')
        self.prediction = None
        self.previous = None
        self.applied_wrench = (0.,0.,0.)

    def _anchor(self, tractor, trailer):
        h1 = _rotate(self.parameters.tractor.hitch_x_m,0.,tractor.yaw_rad)
        h2 = _rotate(self.parameters.trailer.hitch_x_m,0.,trailer.yaw_rad)
        hx, hy = tractor.x_m+h1[0], tractor.y_m+h1[1]
        hvx = tractor.vx_mps-tractor.yaw_rate_radps*h1[1]
        hvy = tractor.vy_mps+tractor.yaw_rate_radps*h1[0]
        return BodyState(hx-h2[0],hy-h2[1],trailer.yaw_rad,
                         hvx+trailer.yaw_rate_radps*h2[1],
                         hvy-trailer.yaw_rate_radps*h2[0],trailer.yaw_rate_radps)

    @staticmethod
    def _validate_observation(obs):
        if not isinstance(obs,Observation) or not isinstance(obs.tractor,BodyState):
            raise ValueError('expected a native Observation with BodyState')
        if type(obs.frame) is not int or obs.frame < 0:
            raise ValueError('invalid native frame')
        t = obs.tractor
        for v in (obs.time_s,t.x_m,t.y_m,t.yaw_rad,t.vx_mps,t.vy_mps,t.yaw_rate_radps,*obs.bootstrap_acceleration):
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):
                raise ValueError('non-finite native observation')
        if len(obs.bootstrap_acceleration)!=3:
            raise ValueError('bootstrap_acceleration needs three components')

    def advance(self, observation, dt_s, trailer_brake=0., *, feedback_enabled=True):
        self._validate_observation(observation)
        if not isinstance(feedback_enabled,bool):
            raise ValueError('feedback_enabled must be boolean')
        if isinstance(dt_s,bool) or not math.isfinite(dt_s) or not 0 < dt_s <= .1:
            raise ValueError('coupling dt must be in (0, 0.1]')
        controls = Controls(trailer_brake=trailer_brake)
        t = observation.tractor
        if self.previous is not None:
            elapsed = observation.time_s-self.previous.time_s
            if observation.frame!=self.previous.frame+1 or elapsed<=0:
                raise ValueError('missing/duplicate/out-of-order native frame')
            if not math.isclose(elapsed,self.prediction.time_s-self.previous.time_s,abs_tol=1e-5):
                raise ValueError('native clock differs from the prepared interval')
            old = self.previous.tractor
            mass = self.parameters.tractor.mass_kg
            inertia = self.parameters.tractor.yaw_inertia_kg_m2
            free = ((t.vx_mps-old.vx_mps)/elapsed-self.applied_wrench[0]/mass,
                    (t.vy_mps-old.vy_mps)/elapsed-self.applied_wrench[1]/mass,
                    (t.yaw_rate_radps-old.yaw_rate_radps)/elapsed-self.applied_wrench[2]/inertia)
            prior = self.prediction.trailer
        else:
            free = tuple(observation.bootstrap_acceleration)
            prior = BodyState(yaw_rad=t.yaw_rad)
        if not all(math.isfinite(v) and abs(v)<=100 for v in free):
            raise ValueError('native free acceleration outside experimental domain')
        anchored = self._anchor(t,prior)
        if self.previous is None:
            pos = velocity = energy = 0.
        else:
            pos = math.hypot(anchored.x_m-prior.x_m,anchored.y_m-prior.y_m)
            velocity = math.hypot(anchored.vx_mps-prior.vx_mps,anchored.vy_mps-prior.vy_mps)
            mass = self.parameters.trailer.mass_kg
            energy = .5*mass*(anchored.vx_mps**2+anchored.vy_mps**2-prior.vx_mps**2-prior.vy_mps**2)
            if pos>self.max_position_correction_m or velocity>self.max_velocity_correction_mps:
                raise ValueError('native/trailer reconciliation too large; stop, do not conceal drift')
        state = State(observation.time_s,t,anchored)
        prediction,wrench = self.model.predict(state,controls,dt_s,free)
        if feedback_enabled and (math.hypot(*wrench[:2])>self.max_force_n or abs(wrench[2])>self.max_moment_nm):
            raise ValueError('hitch wrench exceeds experimental bound; no silent clipping')
        result = CouplingStep(prediction,wrench[:2],wrench[2],free,pos,velocity,energy,
                              observation.time_s,observation.frame,feedback_enabled)
        # The caller must apply this wrench once and advance precisely one native tick.
        self.prediction = prediction
        self.previous = observation
        self.applied_wrench = wrench if feedback_enabled else (0.,0.,0.)
        return result

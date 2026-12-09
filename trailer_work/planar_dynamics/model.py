"""Two planar rigid bodies joined by an ideal, yaw-free kingpin.

SI units, x forward, y left, counterclockwise yaw positive. Body origins are
centres of mass, not CARLA actor origins. Axles represent axle pairs, not wheels.
Static vertical loads, regularized slip angles, friction-circle saturation;
no roll, pitch, wheel rotation, drivetrain, ABS, contact, or real-truck calibration.

For q=(x1,y1,psi1,x2,y2,psi2), the hitch constraint is
g=p1+R1*h1-p2-R2*h2=0. Solve M*a=Q+J.T*lambda and
J*a=-Jdot*v using a 2x2 Schur complement, rather than a stiff penalty spring.
RK4 is followed by mass-weighted position/velocity projection. Its small
numerical corrections are not physical forces or collision impulses.
"""

from dataclasses import dataclass, fields
import json
import math
from pathlib import Path


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')


def _positive(name, value, allow_zero=False):
    _finite(name, value)
    if value < 0 or (not allow_zero and value == 0):
        raise ValueError(f'{name} must be {">= 0" if allow_zero else "> 0"}')


def _clip(value, limit):
    return max(-limit, min(limit, value))


def _rotate(x, y, angle):
    c, s = math.cos(angle), math.sin(angle)
    return c*x-s*y, s*x+c*y


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def wrap_pi(angle):
    return (angle+math.pi) % (2*math.pi)-math.pi


@dataclass(frozen=True)
class Axle:
    name: str
    x_m: float
    cornering_stiffness_n_per_rad: float
    max_brake_force_n: float
    drive_fraction: float = 0.0
    steered: bool = False

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('axle name must be non-empty')
        _finite('axle x_m', self.x_m)
        for name in ('cornering_stiffness_n_per_rad', 'max_brake_force_n', 'drive_fraction'):
            _positive(name, getattr(self, name), allow_zero=True)
        if not isinstance(self.steered, bool):
            raise ValueError('steered must be boolean')


@dataclass(frozen=True)
class Body:
    mass_kg: float
    yaw_inertia_kg_m2: float
    hitch_x_m: float
    axles: tuple
    drag_area_m2: float = 0.0

    def __post_init__(self):
        _positive('mass_kg', self.mass_kg)
        _positive('yaw_inertia_kg_m2', self.yaw_inertia_kg_m2)
        _finite('hitch_x_m', self.hitch_x_m)
        _positive('drag_area_m2', self.drag_area_m2, allow_zero=True)
        if not isinstance(self.axles, tuple) or not self.axles:
            raise ValueError('axles must be a non-empty tuple')
        if not all(isinstance(a, Axle) for a in self.axles):
            raise ValueError('axles must contain Axle instances')
        if len({a.name for a in self.axles}) != len(self.axles):
            raise ValueError('axle names must be unique within each body')


@dataclass(frozen=True)
class Parameters:
    tractor: Body
    trailer: Body
    placeholder: bool = True
    schema_version: int = 1
    gravity_mps2: float = 9.81
    friction_coefficient: float = 0.8
    rolling_resistance_coefficient: float = 0.006
    air_density_kg_m3: float = 1.225
    max_drive_force_n: float = 40000.0
    slip_regularization_mps: float = 0.5
    steering_time_constant_s: float = 0.2
    max_steering_rate_radps: float = 0.18
    max_steering_angle_rad: float = 0.18
    max_articulation_rad: float = 1.2
    max_substep_s: float = 0.005

    def __post_init__(self):
        if not isinstance(self.tractor, Body) or not isinstance(self.trailer, Body):
            raise ValueError('tractor and trailer must be Body instances')
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError('unsupported parameter schema_version')
        if not isinstance(self.placeholder, bool):
            raise ValueError('placeholder must be boolean')
        for name in ('gravity_mps2', 'friction_coefficient', 'slip_regularization_mps',
                     'steering_time_constant_s', 'max_steering_rate_radps',
                     'max_steering_angle_rad', 'max_articulation_rad', 'max_substep_s'):
            _positive(name, getattr(self, name))
        for name in ('rolling_resistance_coefficient', 'air_density_kg_m3', 'max_drive_force_n'):
            _positive(name, getattr(self, name), allow_zero=True)
        if self.max_steering_angle_rad >= math.pi/2 or self.max_articulation_rad >= math.pi:
            raise ValueError('invalid steering/articulation limit')
        if self.max_substep_s > 0.02:
            raise ValueError('max_substep_s must not exceed 0.02 s; perform a convergence check')
        front = [a for a in self.tractor.axles if a.steered]
        rear = [a for a in self.tractor.axles if not a.steered]
        if len(front) != 1 or not rear:
            raise ValueError('static load model needs one tractor steering axle and rear axles')
        if not math.isclose(sum(a.drive_fraction for a in self.tractor.axles), 1.0, abs_tol=1e-12):
            raise ValueError('tractor drive fractions must sum to 1')
        if any(a.steered or a.drive_fraction for a in self.trailer.axles):
            raise ValueError('trailer axles must be passive and unsteered')
        if front[0].x_m <= sum(a.x_m for a in rear)/len(rear):
            raise ValueError('tractor front axle must be ahead of rear axle group')
        # Validate the chosen static equalizer approximation during construction.
        self.static_loads()

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        for key in ('tractor', 'trailer'):
            body = dict(data[key])
            body['axles'] = tuple(Axle(**a) for a in body['axles'])
            data[key] = Body(**body)
        return cls(**data)

    def static_loads(self):
        """Return tractor/trailer axle loads and downward load on tractor hitch.

        Equal loads inside each rear group are an explicit suspension-equalizer
        approximation. This is static level-ground equilibrium, not load transfer.
        """
        t, s, g = self.tractor, self.trailer, self.gravity_mps2
        sx = sum(a.x_m for a in s.axles)/len(s.axles)
        if not s.hitch_x_m > 0 > sx:
            raise ValueError('trailer COM must lie between kingpin and mean axle position')
        trailer_axle_total = s.mass_kg*g*s.hitch_x_m/(s.hitch_x_m-sx)
        hitch_load = s.mass_kg*g-trailer_axle_total
        front = next(a for a in t.axles if a.steered)
        rear = [a for a in t.axles if not a.steered]
        rx = sum(a.x_m for a in rear)/len(rear)
        front_load = (t.mass_kg*g*(-rx)+hitch_load*(t.hitch_x_m-rx))/(front.x_m-rx)
        rear_total = t.mass_kg*g+hitch_load-front_load
        if front_load <= 0 or rear_total <= 0:
            raise ValueError('static tractor axle loads must be positive')
        return (tuple(front_load if a.steered else rear_total/len(rear) for a in t.axles),
                tuple(trailer_axle_total/len(s.axles) for _ in s.axles), hitch_load)


@dataclass(frozen=True)
class BodyState:
    x_m: float = 0.0
    y_m: float = 0.0
    yaw_rad: float = 0.0
    vx_mps: float = 0.0  # world frame
    vy_mps: float = 0.0
    yaw_rate_radps: float = 0.0

    @property
    def longitudinal_speed_mps(self):
        return _rotate(self.vx_mps, self.vy_mps, -self.yaw_rad)[0]


@dataclass(frozen=True)
class State:
    time_s: float
    tractor: BodyState
    trailer: BodyState
    steering_rad: float = 0.0  # actual front road-wheel angle

    @property
    def articulation_rad(self):
        return wrap_pi(self.tractor.yaw_rad-self.trailer.yaw_rad)


@dataclass(frozen=True)
class Controls:
    steering_rad: float = 0.0  # target front road-wheel angle, left positive
    throttle: float = 0.0  # signed drive fraction: negative requests reverse traction
    tractor_brake: float = 0.0
    trailer_brake: float = 0.0

    def __post_init__(self):
        for f in fields(self):
            _finite(f.name, getattr(self, f.name))
        if abs(self.throttle) > 1 or not 0 <= self.tractor_brake <= 1 or not 0 <= self.trailer_brake <= 1:
            raise ValueError('throttle must be in [-1,1], brake fractions in [0,1]')


@dataclass(frozen=True)
class AxleForce:
    body: str
    name: str
    normal_load_n: float
    slip_angle_rad: float
    longitudinal_force_n: float  # wheel frame, after friction-circle clipping
    lateral_force_n: float
    friction_utilization: float


@dataclass(frozen=True)
class Evaluation:
    acceleration: tuple  # world ax1,ay1,r_dot1,ax2,ay2,r_dot2
    external_generalized_force: tuple
    hitch_force_on_tractor_n: tuple  # world Fx,Fy; trailer receives its negative
    axle_forces: tuple
    hitch_position_error_m: float
    hitch_velocity_error_mps: float
    hitch_acceleration_error_mps2: float
    kinetic_energy_j: float
    hitch_power_w: float


class Model:
    def __init__(self, parameters):
        self.parameters = parameters
        t, s = parameters.tractor, parameters.trailer
        self.mass = (t.mass_kg, t.mass_kg, t.yaw_inertia_kg_m2,
                     s.mass_kg, s.mass_kg, s.yaw_inertia_kg_m2)
        self.inverse_mass = tuple(1/m for m in self.mass)
        self.loads = parameters.static_loads()

    def initial_state(self, speed_mps=0.0, yaw_rad=0.0, articulation_rad=0.0):
        for name, value in [('speed', speed_mps), ('yaw', yaw_rad), ('articulation', articulation_rad)]:
            _finite(name, value)
        p = self.parameters
        if abs(wrap_pi(articulation_rad)) >= p.max_articulation_rad:
            raise ValueError('initial articulation exceeds supported domain')
        yaw2 = yaw_rad-articulation_rad
        h1 = _rotate(p.tractor.hitch_x_m, 0, yaw_rad)
        h2 = _rotate(p.trailer.hitch_x_m, 0, yaw2)
        vx, vy = _rotate(speed_mps, 0, yaw_rad)
        return State(0.0, BodyState(0, 0, yaw_rad, vx, vy),
                     BodyState(h1[0]-h2[0], h1[1]-h2[1], yaw2, vx, vy))

    @staticmethod
    def _pack(state):
        t, s = state.tractor, state.trailer
        return (t.x_m, t.y_m, t.yaw_rad, s.x_m, s.y_m, s.yaw_rad,
                t.vx_mps, t.vy_mps, t.yaw_rate_radps, s.vx_mps, s.vy_mps, s.yaw_rate_radps,
                state.steering_rad)

    @staticmethod
    def _unpack(time_s, z):
        return State(time_s, BodyState(*z[:3], *z[6:9]), BodyState(*z[3:6], *z[9:12]), z[12])

    def _validate_state(self, state):
        if not isinstance(state, State):
            raise ValueError('state must be State')
        z = self._pack(state)
        for value in (state.time_s, *z):
            _finite('state', value)
        if abs(state.steering_rad) > self.parameters.max_steering_angle_rad+1e-9:
            raise ValueError('actual steering outside model limits')
        if abs(state.articulation_rad) >= self.parameters.max_articulation_rad:
            raise ValueError('articulation limit reached; stop rather than simulate body interpenetration')
        j, g, _ = self._constraint(z)
        if math.hypot(*g) > 1e-6 or math.hypot(*(_dot(row, z[6:12]) for row in j)) > 1e-6:
            raise ValueError('initial state violates hitch position/velocity constraints')

    def _constraint(self, z):
        h1 = _rotate(self.parameters.tractor.hitch_x_m, 0, z[2])
        h2 = _rotate(self.parameters.trailer.hitch_x_m, 0, z[5])
        j = ((1., 0., -h1[1], -1., 0., h2[1]),
             (0., 1., h1[0], 0., -1., -h2[0]))
        g = (z[0]+h1[0]-z[3]-h2[0], z[1]+h1[1]-z[4]-h2[1])
        jdot_v = (-z[8]**2*h1[0]+z[11]**2*h2[0],
                  -z[8]**2*h1[1]+z[11]**2*h2[1])
        return j, g, jdot_v

    def _constraint_solve(self, j, rhs):
        w = self.inverse_mass
        a = sum(j[0][i]*w[i]*j[0][i] for i in range(6))
        b = sum(j[0][i]*w[i]*j[1][i] for i in range(6))
        d = sum(j[1][i]*w[i]*j[1][i] for i in range(6))
        determinant = a*d-b*b
        if not math.isfinite(determinant) or determinant <= 0:
            raise ArithmeticError('singular hitch constraint matrix')
        return ((d*rhs[0]-b*rhs[1])/determinant,
                (a*rhs[1]-b*rhs[0])/determinant)

    def _forces(self, z, controls):
        p = self.parameters
        q, axle_results = [], []
        for k, (label, body, loads, brake) in enumerate([
                ('tractor', p.tractor, self.loads[0], controls.tractor_brake),
                ('trailer', p.trailer, self.loads[1], controls.trailer_brake)]):
            offset = 3*k
            yaw = z[offset+2]
            vx, vy = _rotate(z[6+offset], z[7+offset], -yaw)
            rate = z[8+offset]
            fx = -0.5*p.air_density_kg_m3*body.drag_area_m2*vx*abs(vx)
            fy = torque = 0.0
            for axle, load in zip(body.axles, loads):
                steer = z[12] if axle.steered else 0.0
                wx, wy = _rotate(vx, vy+rate*axle.x_m, -steer)
                slip = math.atan2(wy, math.hypot(wx, p.slip_regularization_mps))
                direction = math.tanh(wx/p.slip_regularization_mps)
                drive = controls.throttle*p.max_drive_force_n*axle.drive_fraction
                tx = drive-(brake*axle.max_brake_force_n
                            + p.rolling_resistance_coefficient*load)*direction
                ty = -axle.cornering_stiffness_n_per_rad*slip
                limit = p.friction_coefficient*load
                scale = min(1.0, limit/max(math.hypot(tx, ty), 1e-30))
                tx, ty = tx*scale, ty*scale
                bx, by = _rotate(tx, ty, steer)
                fx, fy, torque = fx+bx, fy+by, torque+axle.x_m*by
                axle_results.append(AxleForce(label, axle.name, load, slip, tx, ty,
                                              math.hypot(tx, ty)/limit))
            gx, gy = _rotate(fx, fy, yaw)
            q.extend((gx, gy, torque))
        return tuple(q), tuple(axle_results)

    def _evaluate(self, z, controls):
        q, axles = self._forces(z, controls)
        j, g, jd = self._constraint(z)
        free_a = tuple(q[i]*self.inverse_mass[i] for i in range(6))
        force = self._constraint_solve(j, tuple(-jd[i]-_dot(j[i], free_a) for i in range(2)))
        acceleration = tuple(free_a[i]+self.inverse_mass[i]*(j[0][i]*force[0]+j[1][i]*force[1])
                             for i in range(6))
        violation = tuple(_dot(row, z[6:12]) for row in j)
        acceleration_violation = tuple(_dot(j[i], acceleration)+jd[i] for i in range(2))
        energy = 0.5*sum(m*v*v for m, v in zip(self.mass, z[6:12]))
        return Evaluation(acceleration, q, force, axles, math.hypot(*g),
                          math.hypot(*violation), math.hypot(*acceleration_violation),
                          energy, _dot(force, violation))

    def evaluate(self, state, controls=Controls()):
        self._validate_state(state)
        if not isinstance(controls, Controls):
            raise ValueError('controls must be Controls')
        return self._evaluate(self._pack(state), controls)

    def _derivative(self, z, controls):
        p = self.parameters
        target = _clip(controls.steering_rad, p.max_steering_angle_rad)
        steering_rate = _clip((target-z[12])/p.steering_time_constant_s, p.max_steering_rate_radps)
        return (*z[6:12], *self._evaluate(z, controls).acceleration, steering_rate)

    def _project(self, z):
        z = list(z)
        for _ in range(10):
            j, g, _ = self._constraint(z)
            if math.hypot(*g) < 1e-11:
                break
            correction = self._constraint_solve(j, g)
            for i in range(6):
                z[i] -= self.inverse_mass[i]*(j[0][i]*correction[0]+j[1][i]*correction[1])
        else:
            raise ArithmeticError('hitch position projection did not converge')
        j, _, _ = self._constraint(z)
        correction = self._constraint_solve(j, tuple(_dot(row, z[6:12]) for row in j))
        for i in range(6):
            z[6+i] -= self.inverse_mass[i]*(j[0][i]*correction[0]+j[1][i]*correction[1])
        return tuple(z)

    def step(self, state, controls, dt_s):
        """Advance held controls; subdivide dt using the configured integration step.

        No world.tick(), sleeps, imports of carla/rclpy, or external I/O occur.
        Inputs/state objects are immutable. Errors do not modify the old state.
        """
        self._validate_state(state)
        if not isinstance(controls, Controls):
            raise ValueError('controls must be Controls')
        _positive('dt_s', dt_s)
        if dt_s > 1.0:
            raise ValueError('dt_s exceeds 1 second; advance in bounded intervals')
        count = max(1, math.ceil(dt_s/self.parameters.max_substep_s))
        h = dt_s/count
        z = self._pack(state)
        for _ in range(count):
            k1 = self._derivative(z, controls)
            k2 = self._derivative(tuple(a+h*b/2 for a, b in zip(z, k1)), controls)
            k3 = self._derivative(tuple(a+h*b/2 for a, b in zip(z, k2)), controls)
            k4 = self._derivative(tuple(a+h*b for a, b in zip(z, k3)), controls)
            z = self._project(tuple(a+h*(b+2*c+2*d+e)/6 for a, b, c, d, e in zip(z, k1, k2, k3, k4)))
            if not all(math.isfinite(v) for v in z):
                raise ArithmeticError('non-finite integrated state')
            if abs(wrap_pi(z[2]-z[5])) >= self.parameters.max_articulation_rad:
                raise ValueError('articulation limit reached; no jackknife/contact model')
        result = self._unpack(state.time_s+dt_s, z)
        self._validate_state(result)
        return result

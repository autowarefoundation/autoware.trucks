# Planar tractor / semi-trailer coupled dynamics (offline prototype)

A stand-alone implementation using only the Python standard library. It does not depend on UE, CARLA, ROS, NumPy or SciPy.
The offline entry points in this directory do not connect to any server. The model is reused by the neighbouring
`native_coupling` module to compute the trailer forces in the main CARLA simulation; the coupling layer takes care of
networking and physics feedback.

**Status (as of 2026-10-22): this directory is a stand-alone offline model; `native_coupling` uses its trailer forces
inside CARLA. The parameters are still placeholders and are not calibrated to a real vehicle. The offline
`placeholder_parameters.json` does not control the main scene; the main scene reads
`real_params/vehicle_parameters_to_fill.json`.**

## Implemented physics

- Tractor and trailer each have a mass, planar position, velocity, heading and yaw inertia.
- The kingpin connection point has the same position, velocity and acceleration on both bodies; the two-way
  constraint force is solved with a Lagrange multiplier.
- Default layout: one steered front axle, a tandem rear axle group on the tractor and a three-axle group on the trailer;
  the static axle load is shared equally inside an axle group.
- The static load is carried jointly by the kingpin and the axles, so the whole trailer mass is not added to the
  tractor tyres.
- Per axle: lateral tyre force, drive force, brake force and rolling resistance; the resultant is limited by a
  friction circle.
- Simplified longitudinal aerodynamic drag; first-order steering response with a steering-rate limit.
- Forward and reverse motion use the same equations of motion. Beyond the articulation range the computation
  stops; the heading is not frozen to pass off an invalid result.
- RK4 with small time steps and a mass-weighted projection of the connection constraint; the connection error and the
  internal-force power are reported as diagnostics.

**Not implemented:** roll/rollover, pitch, suspension, dynamic axle-load transfer, left/right wheel differences,
wheel speed and longitudinal tyre slip ratio, ABS, engine torque curve, gearbox, slopes, road contact, body collision
and body-to-body contact.

The tyre is a simplified force model: "regularised slip angle + cornering stiffness + friction circle". The low-speed
regularisation keeps the model continuous near standstill, but it does not model static-friction locking. When braking
towards a stop it uses a smooth resistance; it must not be used as a real parking-brake model.

## Running

Run these from the package root (the directory that contains `trailer_work/`):

```bash
# Physics and numerical tests, no server access
python3 -B -m unittest discover -s trailer_work/planar_dynamics/tests -v

# The six offline scenarios; results are written to this directory's results/
python3 -B trailer_work/planar_dynamics/run_scenarios.py

# Run a single scenario and write to a chosen directory
python3 -B trailer_work/planar_dynamics/run_scenarios.py --scenario turn --duration 20 --output /tmp/planar_turn

# Use your own parameters; this still does not declare them validated on a real vehicle
python3 -B trailer_work/planar_dynamics/run_scenarios.py --parameters /path/to/parameters.json --output /tmp/planar_real_parameters
```

`--dt` is the control-input hold time, 0.01 s by default; the internal integration step is not larger than
`max_substep_s` in the parameters (0.005 s by default). `--sample-period` defaults to 0.05 s and only affects the CSV
sampling; it does not lower the internal integration rate. The command overwrites the scenario CSV files and
`summary.json` of the same name in the output directory, so use a different output directory to keep earlier results.

Default scenarios:

| Name | Content |
|---|---|
| acceleration | Example closed-loop speed control from standstill to 4 m/s |
| turn | Initial speed 4 m/s; a 0.07 rad left-turn target applied after 2 s |
| s_bend | Initial speed 4 m/s, sinusoidal steering |
| brake_tractor_only | Initial speed 8 m/s; only the tractor brakes after 2 s |
| brake_both | Same initial conditions; both vehicles brake after 2 s |
| brake_delayed | The trailer brakes 0.4 s later than the tractor; an input-scheduling example, not a calibrated air-brake actuator model |

## Parameters and coordinates

The numbers in `placeholder_parameters.json` were written to check the behaviour of the code. They were not taken from a
server or from a real vehicle:

- Tractor mass 8000 kg; trailer including an assumed payload 20000 kg.
- Tractor yaw inertia 40000 kg·m²; trailer 250000 kg·m².
- Tractor kingpin local x = -1.7 m; trailer kingpin local x = 4 m and equivalent rear axle group x = -4 m, so the
  distance from kingpin to axle group is 8 m.
- All quantities are in SI units; x points forward, y points left, counter-clockwise is positive; the steering input
  is the front wheel angle in rad.
- **The origin of both bodies is at their own centre of gravity.** It is not the CARLA actor origin. Real-vehicle or
  CARLA geometry must first be converted to this reference point.
- The tyre cornering stiffness is in N/rad per axle and the brake parameter is the maximum force per axle in N; do not
  fill in CARLA's `lat_stiff_value` or the wheel brake torque directly.
- `yaw_inertia_kg_m2` is the yaw inertia of the body, not the engine inertia in CARLA's `VehiclePhysicsControl.moi`.
- The trailer mass must include the body, chassis and payload of the case being run; the same trailer mass must not be
  added again to the tractor mass.
- When the load changes, update the mass, the kingpin/axle positions relative to the centre of gravity, and the inertia
  together; the default equal sharing on the heavy axles is only a static-equilibrium approximation.

`placeholder=false` is only a declaration by the user, not a validation certificate; `real_vehicle_validated` in the
results is always false.

## Equations and numerical method

Let the generalised position be `q=(x1,y1,ψ1,x2,y2,ψ2)` and let h1, h2 be the local vectors from each centre of
gravity to the kingpin.

```text
g(q) = p1 + R(ψ1)h1 - p2 - R(ψ2)h2 = 0
J = ∂g/∂q
M q̈ = Q + Jᵀ λ
J q̈ = -J̇ q̇
λ = (J M⁻¹ Jᵀ)⁻¹ (-J̇ q̇ - J M⁻¹ Q)
```

M contains the mass and yaw inertia of both vehicles; Q comes from tyres, drive, brakes and resistance. λ is the
reaction force of the trailer on the tractor in world coordinates; the trailer takes -λ, and both vehicles receive the
moment produced by the lever arm to the connection point.

Only the two planar translational degrees of freedom of the connection point are constrained. Relative yaw is not
constrained and there is no joint torsion spring. The pitch/roll freedoms of a three-dimensional fifth wheel are not part
of this prototype. `max_articulation_rad` is the boundary of the computation domain, not a model of a mechanical stop.

Every integration sub-step is solved with RK4, followed by a mass-weighted position/velocity projection that suppresses
numerical drift; the projection is a numerical correction and must not be interpreted as a real impulse. Non-smooth
points such as the steering-rate limit and friction saturation lower the overall observed order of convergence, so fourth-order convergence
must not be claimed for every scenario.

The formulas, constraints and integrator were implemented for this project and do not copy the linear small-angle models
of the papers below. Conceptual references:

- [Tractor and semi-trailer dynamics: connection forces, tyre forces and constraints](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0277358).
- [Chrono's three-dimensional fifth-wheel connection model](https://api.projectchrono.org/10.0.0/classchrono_1_1vehicle_1_1_ch_chassis_connector_fifth_wheel.html); this program does not use or install Chrono.

## Output and validation limits

Each scenario writes a CSV with: the poses, velocities, yaw rates and accelerations of both vehicles, the articulation
angle, steering, throttle, both vehicles' brakes, the kingpin reaction forces on both sides, the normal load, slip angle
and longitudinal/lateral force of every axle, plus the connection-point position/velocity/acceleration residuals, the
internal-force power of the connection and the kinetic energy.

`results/summary.json` stores the hash of the original parameters, the hash of the code, the parameters actually used,
the static axle loads, the scenario metrics and a comparison across the 0.01/0.005/0.0025 s time steps. The stopping
distance is counted from the moment of the brake request with a speed threshold of 0.05 m/s, not from the start of the
simulation.

`numeric_checks_passed` only checks the connection residual, the internal-force power of the connection and the
friction-circle constraint. **It does not mean real-vehicle accuracy, controller safety or acceptance of the behaviour in CARLA.**

Test coverage: static equilibrium, analytic solution for straight motion under constant force, load changes, brake
reaction forces, friction circle, brake energy dissipation, momentum/angular momentum/energy without external force,
mirror symmetry, connection constraint in turns, reversing, stopping, time-step convergence and input rejection.

## Boundaries when connecting to CARLA

This prototype has no renderer and no ROS adapter, and it does not replace the native Ackermann model of the server.
To couple an external full-vehicle dynamics model one must define clearly: the single motion solver, the sources of the
velocity and IMU state, the conversion between the CARLA actor origin and the centre of gravity, clock/sensor timing, road
contact and collision handling. The native physics and an external model must not both decide the motion of the same
vehicle.

The next stage should import confirmed geometry and mass parameters first, check the real vehicle's acceleration,
braking and steering response, and only then do interface validation in an isolated environment. The existing server code
and its wheel-parameter write-back fix stay unchanged.

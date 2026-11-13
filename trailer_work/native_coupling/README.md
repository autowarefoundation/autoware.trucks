# native_coupling: external planar trailer on the native CARLA tractor

Couples the planar tractor/semi-trailer model in `../planar_dynamics` to the native CARLA 0.9.16 tractor
(`vehicle.carlamotors.european_hgv`). A host process (the CARLA Bridge, added in a later commit) loads this package from source
and calls it once per tick, before `world.tick()`; the host's synchronous tick owner stays the only process
that advances the world.

**Status: experimental.** The trailer parameters are placeholders, the model is horizontal-plane only, and the trailer
body is a placeholder made of unit primitives. It has not been compared with real-vehicle data.

## What it does

At start-up `runtime.py`:

1. checks that the native physics that was requested was really applied (`readback.py`);
2. measures the tractor's real centre of mass from pure rotations (`com_calibration.py`; the `center_of_mass` of the
   physics control is only a nudge of the blueprint value);
3. runs a free-body probe that measures force duration, impulse units and raw torque response (`probe.py`), and, when
   enabled, a probe for the kingpin load (`pin_load.py`).

Every tick it then:

1. takes the tractor state from the world snapshot and converts it to the model's frame (`adapter.py`);
2. advances the planar trailer and solves the kingpin impulse (`impulse_coupler.py`): a bilateral inelastic impulse that
   removes the relative kingpin velocity at the observation boundary, applied equally and oppositely to both bodies;
3. applies the resulting wrench to the CARLA tractor with batch commands (`adapter.apply_wrench`);
4. applies the constant kingpin vertical load (`pin_load.py`, see below);
5. moves the placeholder trailer body (`visual.py`) and writes one row per frame to `frames.csv`.

## Files

| File | Purpose |
|---|---|
| `runtime.py` | the per-tick runtime, output files, safety aborts |
| `impulse_coupler.py` | momentum-conserving kingpin impulse (used by `runtime.py`) |
| `coupler.py` | earlier predictive partitioned coupler; not used by `runtime.py`, kept with its tests |
| `adapter.py` | CARLA coordinate and calibrated wrench conversion |
| `readback.py` | verifies the requested native physics after a tick |
| `com_calibration.py` | fits the real centre-of-mass offset |
| `probe.py` | free-body force/torque probe, small RPC helpers |
| `pin_load.py` | static vertical kingpin load on the tractor |
| `visual.py`, `visual_fixture.py` | placeholder trailer body and its display-error audit; ray check of the real geometry |
| `private_server.py` | disposable CARLA server for experiments (never attaches to an existing one) and the step helper |
| `tests/` | unit tests, no simulator needed |

## Configuration

The runtime reads two option blocks, `trailer_dynamics` and `trailer_visual`, from the host's rig file:

- `trailer_dynamics`: `enabled`, `module_root` and `parameters_file` (relative to the rig file), `output_directory`,
  `tractor_geometry_frame`, `controller_gains_per_second`, `max_forward_speed_mps` (the runtime aborts above it;
  default 4.5 m/s) and `vertical_pin_load`.
- `trailer_visual`: body size and height above the road, kingpin position, wheel size, `max_render_hitch_error_m`.

The trailer's own parameters (mass, inertia, kingpin and axle positions, tyre stiffness, brake limits) are read from
`trailer_work/real_params/vehicle_parameters_to_fill.json`, which is marked `"placeholder": true`.
The trailer mass must not be added to the tractor's native mass again.

## Kingpin vertical load

The native tractor carries only its own mass, so its tyres are under-loaded. `pin_load.py` adds the load that the kingpin
puts on the tractor (from the model's static equilibrium) as a held downward force at the centre of gravity plus the
pitch couple that moves it to the kingpin. It is ramped in over `ramp_s`, checked once at standstill (pitch and roll
below `max_pitch_deg`), and applied every tick. At start-up a free-body probe checks that `ApplyForce` delivers the
expected impulse (within 6 %) and finds the sign of the pitch torque. Limits: static only, no load transfer, no roll and
no slope term, and the size of the pitch couple has not been verified.

## Placeholder trailer body

`visual.py` builds the body from engine primitives: 1 m cubes (a 12.5 x 2.5 x 2.5 m body is 13 x 3 x 3 cubes) and unit
cylinders as wheels, spawned as `static.prop.mesh` actors with physics and collisions off. In CARLA 0.9.16 `SetTransform`
resets the mesh scale, so only unit-size meshes can be moved reliably; other sizes need a cooked asset. Wheels do not
turn. The camera sees the predicted pose; the error after the tick is audited every frame. A value above
`max_render_hitch_error_m` is logged as a warning; a large error, a sustained error or a non-finite value aborts.
The body is only a visual aid: it has no collision and is not used for any safety decision.

## Tests

From the directory that contains `trailer_work/`:

```bash
python3 -m pytest -q trailer_work/planar_dynamics/tests trailer_work/native_coupling/tests
```

## Limits

- Horizontal plane only: no 3D trailer body, no trailer collision, no roll/pitch, no suspension.
- Parameters are placeholders; the response has not been compared with a real vehicle.
- The planar model was verified only in isolated cases up to 5 m/s.
- Only one process may call `world.tick()`; this package never creates a second clock.

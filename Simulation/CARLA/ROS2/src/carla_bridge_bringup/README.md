# Vision Pilot Bringup

Launch files and CARLA scene setup for Vision Pilot.

The current tasks are dynamics calibration and investigation of recurrent curve stopping; full closed-loop acceptance remains incomplete.

The truck rig is `Simulation/CARLA/ROS2/config/carla916_truck.json`.
`scripts/config_carla.py::_apply_vehicle_physics` reads the blueprint's physics control,
overrides a supported subset and applies it when spawning the hero. Omitted fields retain blueprint defaults;
unknown non-comment physics keys are rejected by validation. Restarting this scene loads Town04 and recreates actors.
Requested physics fields are read back and compared; the coupled runtime also checks hero_physics_readback before activation.

The truck rig enables `npc_following`. Traffic Manager uses a 3 m/s target speed,
12 m follow distance, hero collision detection, and no automatic lane changes.
NPCs are spawned outside a 20 m radius around the hero spawn.

`carla_bridge_bringup/npc_following.py` adds an independent guard to the scene's
autopilot NPCs. Before each simulation tick it projects actual bounding boxes
onto each NPC's heading and checks current/predicted lateral overlap with hero.
It reduces the NPC target speed according to bumper gap and truck velocity.
The stopping envelope is `4 m + 1 s * NPC_speed + NPC_speed² / (2 * 3 m/s²)`.
At 3 m/s this is an 8.5 m bumper gap, including reaction and standstill margin.

Inside that envelope the guard unregisters the NPC from Traffic Manager and
applies full brake on each step. It restores autopilot and its follow settings
once the gap is at least 6 m and the allowed follow speed exceeds 0.2 m/s for
1 s. A stopped truck within the requested follow distance keeps the NPC stopped;
the truck pulling away permits automatic resumption. Missing hero telemetry or
an update failure brakes the registered NPCs. Hero control is never changed.

The guard does not require both vehicles to be assigned to the same map lane.
This covers trucks straddling a lane or drifting into an adjacent NPC's corridor.
Separate road heights and vehicles entirely behind the NPC are excluded.
Diagnostics use `[NpcGuard] actor=... mode=FOLLOW/BRAKE/RELEASE ... gap=...`.
`npc_following.guard_enabled=false` disables this guard for comparison tests.
Passenger rigs without `npc_following` retain their existing behavior.

This is a conservative simulation aid using CARLA truth and simple short-term
motion prediction. It is not a general collision-free traffic controller and
does not repair the truck's visual path tracking. Only NPCs spawned with autopilot
by this scene are registered; externally spawned vehicles are not controlled.

Rebuild `carla_bridge_bringup` and restart the bridge to load changes. The package
now installs its Python module as well as launch files and scene scripts.

Truck mode also loads `SynchronousTruckSafetyPublisher` from
`carla_vehicle_speed_publisher` inside this scene process. It samples/publishes
after each completed tick and before the next one; the separate IMU speed node
only publishes speed. This keeps the ray origin and queried world in one physics
frame. Rebuild both packages when changing the safety sampler. The existing ROS
launch arguments remain valid and pass `--control-profile truck` to the scene.
The scene uses ROS launch's Python interpreter (`sys.executable`), with the
matching CARLA 0.9.16 API supplied through `PYTHONPATH`. This keeps ROS dependencies
such as NumPy available even when `PATH` starts with the isolated CARLA virtualenv.

Current trailer integration: trailer_dynamics loads trailer_work/real_params/vehicle_parameters_to_fill.json, applies paired planar kingpin impulses, and updates non-colliding placeholder visuals. This is not a native 3D trailer. The scene remains the sole tick owner. JSON edits require a scene restart. Do not combine tractor and trailer mass in the native tractor mass field. Use an owned, network-isolated instance for active validation; do not run experiments against the user scene without authorization.

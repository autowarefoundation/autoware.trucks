#ifndef VISIONPILOT_PLANNING_HPP
#define VISIONPILOT_PLANNING_HPP

#include <utility>
#include <vector>
#include <common/types.hpp>
#include <common/reference_path.hpp>
#include <planning/longitudinal_planning.hpp>
#include <planning/lateral_planning.hpp>

class Planner {
public:
    // free_road_accel_mps2 <= 0 keeps the IDM default (see LongitudinalPlanner::Config::a_free).
    Planner(double speed_limit, double Lf, double free_road_accel_mps2 = 0.0);

    // Look-ahead curve speed limit from the visible reference path. lat_accel_mps2 <= 0 disables it.
    struct CurvePreview {
        double lat_accel_mps2 = 0.0;   // v_curve = sqrt(lat_accel / kappa)
        double min_m = 10.0, max_m = 35.0;   // evaluate curvature for path x in [min_m, max_m]
        double decel_mps2 = 2.0;       // planned deceleration used to back the limit up to the ego
        double min_speed_mps = 3.0;    // never ask for less than this
        double lag_s = 0.6;            // image-to-brake latency, deducted from the braking distance
        // Slowing toward the cap: request at least overspeed_gain_per_s * (v - cap) of deceleration (0 = IDM only).
        double overspeed_gain_per_s = 0.0;
        // Also cap by the curvature the truck is actually driving (yaw rate / speed), so a bend that has left the
        // preview window (or is closer than it can see) still limits the speed.
        bool use_current_curvature = false;
    };
    void set_curve_preview(const CurvePreview& preview) { curve_preview_ = preview; }
    // Speed [m/s] the truck should be at or below now so that it can reach every upcoming curve's
    // limit by planned braking. 1e9 when disabled, when the path is too short, or on a straight.
    double curve_speed_cap(const std::vector<visionpilot::PathPoint>& reference, double ego_v) const;
    // Speed implied by the curvature being driven right now (same lateral acceleration); 1e9 when disabled,
    // when the curvature is below ~1/250 m, or on non-finite input.
    double current_curve_cap(double yaw_rate_rps, double ego_v) const;
    // min(preview cap, current-curvature cap): what the planner and the Bridge speed cap should use.
    double curve_cap(const std::vector<visionpilot::PathPoint>& reference, double ego_v, double yaw_rate_rps) const;

    // Lateral assist for the delayed, lagging truck response. Both 0 (default) = plain pure pursuit.
    //   predict_s   : advance the ego pose by this long (constant speed and yaw rate, rear-axle bicycle)
    //                 before pure pursuit, so the command is computed for where the truck will be.
    //   yaw_damping : road-wheel rad per rad/s of (yaw rate - speed * path curvature) subtracted from
    //                 the pure-pursuit angle. Path curvature is taken from the visible reference path.
    struct SteerAssist {
        double predict_s = 0.0;
        double yaw_damping = 0.0;
    };
    void set_steer_assist(const SteerAssist& assist) { steer_assist_ = assist; }

    // What the last compute_path_plan() used (read-only diagnostics; never feeds back into control).
    struct PathPlanTrace {
        bool valid = false;
        double target_x_m = 0, target_y_m = 0, rear_x_m = 0, curvature = 0, delta_rad = 0;
        double path_yaw_rad = 0;               // path heading at the target point
        double clamp_unsaturated_delta_rad = 0; // delta before the steering-limit clamp
        double predict_dyaw_rad = 0;           // yaw advanced by the pose prediction (0 = off)
        double damping_rad = 0;                // wheel angle removed by yaw damping (0 = off)
        double kappa_ref = 0;                  // path curvature used as the damping reference
        double yaw_rate_rps = 0;               // yaw rate passed in
        double ref_x0 = 0, ref_y0 = 0, ref_x1 = 0, ref_y1 = 0, ref_x2 = 0, ref_y2 = 0; // first 3 points of the path used
    };
    const PathPlanTrace& last_path_plan_trace() const { return trace_; }

    // Unified longitudinal + lateral plan.
    //
    //   cte           : ego-minus-path lateral error (m), positive = ego left
    //   epsi          : ego heading minus path heading (rad), CCW-positive
    //                    Fusion reports path-minus-ego offsets; negate those
    //                    at the call site before passing them to this API.
    //   kappa          : SIGNED (CCW-positive) road curvature at the ego now
    //                    (1/m).  This is the only road information required.
    //                    Sign matters: it must match the MPC's epsi convention
    //                    (see buildSinePath — the value is -x''/(1+x'^2)^1.5,
    //                    not +). Pass a value sampled at the ego's true
    //                    position (interpolated, not snapped to a sample) to
    //                    keep the prediction smooth.
    //   ego_v          : current ego speed (m/s)
    //   cipo_v         : lead speed (m/s); speed_limit when free road
    //   cipo_distance  : gap (m); 9999.0 when free road
    //
    // The planner remembers the previous kappa internally and extrapolates a
    // filtered, clamped curvature rate over the horizon, so it gets a little
    // look-ahead from current + previous samples alone.  Set KAPPA_RATE_GAIN to
    // 0 in planning.cpp for pure constant-curvature behaviour.
    //
    // Returns { acceleration, [delta_0, delta_1, ..., delta_{N-2}] }.
    // Steering is a road-wheel angle in radians, positive = left turn.
    Plan compute_plan(
        double cte,
        double epsi,
        double kappa,
        double ego_v,
        bool   has_cipo,
        double cipo_v,
        double cipo_distance);

    // Truck: track the sampled forward reference directly from the rear axle.
    // ego_pose is the pose `reference` is expressed in (front-bumper frame); with an invalid pose
    // or yaw_rate_rps the SteerAssist terms are skipped and the result is the plain pure pursuit.
    Plan compute_path_plan(const std::vector<visionpilot::PathPoint>& reference,
                           double ego_v, double wheelbase_m, double rear_axle_offset_m,
                           double observed_min_m, bool nearfield_trusted,
                           bool has_cipo, double cipo_v, double cipo_distance,
                           double steering_limit_rad,
                           const visionpilot::Pose2D& ego_pose = visionpilot::Pose2D{},
                           double yaw_rate_rps = 0.0);

private:
    double L_;            // Front-axle to CoG (m)

    // LongitudinalPlanner::Config cfg_;
    LongitudinalPlanner         longitudinal_planner;
    CurvePreview                curve_preview_;
    SteerAssist                 steer_assist_;
    PathPlanTrace               trace_;
    LateralPlanner              lateral_planner;

    // Curvature-rate estimation (current + previous kappa)
    double prev_kappa_     = 0.0;
    double dkappa_filt_    = 0.0;   // EMA-filtered d(kappa)/ds
    bool   has_prev_kappa_ = false;
};

#endif //VISIONPILOT_PLANNING_HPP

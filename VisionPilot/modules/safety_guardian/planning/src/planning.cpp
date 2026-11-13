#include <cmath>
#include <algorithm>
#include <planning/planning.hpp>

// Spatial step size matching the spatial Lateral MPC horizon step (meters)
constexpr double DS = 0.5;

Planner::Planner(const double speed_limit, const double Lf, const double free_road_accel_mps2)
    : L_(Lf)
      , longitudinal_planner([&]
      {
          LongitudinalPlanner::Config c;
          c.speed_limit = speed_limit;
          c.a_free = free_road_accel_mps2;
          return c;
      }())
{
}

Plan Planner::compute_plan(
    const double cte,
    const double epsi,
    const double kappa,
    const double ego_v,
    const bool has_cipo,
    const double cipo_v,
    const double cipo_distance)
{
    // KAPPA_RATE_GAIN : 1.0 = use estimated curvature rate d(kappa)/ds
    //                   0.0 = constant curvature approximation
    constexpr double KAPPA_RATE_GAIN = 1.0;
    constexpr double RATE_ALPHA = 0.6; // EMA smoothing factor for dkappa_ds
    constexpr double RATE_MAX = 0.15;   // Clamp on |d(kappa)/ds| (1/m^2)

    const double KAPPA_MAX = std::tan(0.436332) / L_; // Maximum achievable curvature (~0.175 /m)

    // Compute spatial derivative d(kappa)/ds using vehicle displacement between loop cycles
    double dkappa_ds = 0.0;
    if (has_prev_kappa_ && KAPPA_RATE_GAIN > 0.0)
    {
        // Cycle displacement along path: ds_cycle = v * dt
        const double ds_cycle = std::max(1e-3, ego_v * dt);
        double raw_dkappa_ds = (kappa - prev_kappa_) / ds_cycle;
        raw_dkappa_ds = std::max(-RATE_MAX, std::min(RATE_MAX, raw_dkappa_ds));

        dkappa_filt_ = RATE_ALPHA * raw_dkappa_ds + (1.0 - RATE_ALPHA) * dkappa_filt_;
        dkappa_ds = KAPPA_RATE_GAIN * dkappa_filt_;
    }
    prev_kappa_ = kappa;
    has_prev_kappa_ = true;

    // Longitudinal Planner
    double acceleration = longitudinal_planner.compute_acceleration(kappa, ego_v, has_cipo, cipo_v, cipo_distance);

    Eigen::VectorXd v_schedule(N);
    {
        double v_plan = ego_v;
        double cipo_plan = cipo_distance;
        for (int i = 0; i < (int)N; i++)
        {
            v_schedule[i] = v_plan;
            double a_plan = longitudinal_planner.compute_acceleration(kappa, v_plan, has_cipo, cipo_v, cipo_plan);
            if (has_cipo)
                cipo_plan = std::max(0.5, cipo_plan + (cipo_v - v_plan) * dt);
            v_plan = std::max(0.0, v_plan + a_plan * dt);
        }
    }

    // ── Spatial Curvature Schedule (Polynomial Reference Curve) ───────────────
    // Fit y(x) = c0 + c1·x + c2·x² + c3·x³ in the path-tangent spatial frame:
    //   c1 = -tan(epsi)    (path heading relative to ego)
    //   c2 = kappa / 2     (ego initial curvature)
    //   c3 = dkappa_ds / 6 (spatial rate of change of curvature)
    //
    // Sample signed curvature k = y'' / (1 + y'²)^1.5 at fixed spatial steps (DS).
    Eigen::VectorXd kappa_schedule(N);
    {
        const double c1 = -std::tan(epsi);
        const double c2 = 0.5 * kappa;
        const double c3 = dkappa_ds / 6.0;
        double x = 0.0; // Spatial distance along path-tangent (meters)

        for (int i = 0; i < (int)N; i++)
        {
            double yp  = c1 + 2.0 * c2 * x + 3.0 * c3 * x * x; // Spatial slope y'(x)
            double ypp = 2.0 * c2 + 6.0 * c3 * x;             // Spatial curvature y''(x)

            double k = ypp / std::pow(1.0 + yp * yp, 1.5);
            kappa_schedule[i] = std::max(-KAPPA_MAX, std::min(KAPPA_MAX, k));

            x += DS; // Advance by fixed spatial increment DS (meters)
        }
    }

    // Lateral Planner (Spatial MPC Execution)
    Eigen::VectorXd state(3);
    state << cte, epsi, kappa;

    auto steering = lateral_planner.compute_steering(L_, state, v_schedule, kappa_schedule);

    // Safety Warnings
    std::vector<Warning> warnings;

    // LLDW / RLDW
    if (cte > 0.5)
    {
        warnings.push_back(Warning::LLDW);
    }
    else if (cte < -0.5)
    {
        warnings.push_back(Warning::RLDW);
    }

    // FCW / AEB
    if (-5.0 <= acceleration && acceleration <= -3.0)
    {
        warnings.push_back(Warning::FCW);
    }
    else if (acceleration < -5.0)
    {
        warnings.push_back(Warning::AEB);
    }

    return {acceleration, steering, warnings};
}

double Planner::curve_speed_cap(const std::vector<visionpilot::PathPoint>& reference, double ego_v) const
{
    constexpr double kNone = 1e9;
    const CurvePreview& c = curve_preview_;
    if (!(c.lat_accel_mps2 > 0.0) || !(c.decel_mps2 > 0.0) || reference.size() < 2) return kNone;
    constexpr double kHeadingBaseline = 2.0;   // heading from y(x+h)-y(x-h) over 2h metres
    constexpr double kCurvatureBaseline = 4.0; // curvature from the heading change over 2h metres
    const double margin = kHeadingBaseline + kCurvatureBaseline;
    const double last = std::min(c.max_m, reference.back().x_m - margin);
    const double first = std::max(c.min_m, reference.front().x_m + margin);
    if (!(last > first)) return kNone;
    const auto heading = [&](double x, double& yaw) {
        double y0, y1, unused;
        if (!visionpilot::path_at_x(reference, x - kHeadingBaseline, y0, unused)
            || !visionpilot::path_at_x(reference, x + kHeadingBaseline, y1, unused)) return false;
        yaw = std::atan2(y1 - y0, 2.0 * kHeadingBaseline);
        return true;
    };
    const double reaction_distance = std::max(0.0, ego_v) * c.lag_s;
    double cap = kNone;
    for (double x = first; x <= last + 1e-9; x += 1.0) {
        double yaw_a, yaw_b;
        if (!heading(x - kCurvatureBaseline, yaw_a) || !heading(x + kCurvatureBaseline, yaw_b)) continue;
        const double kappa = std::abs(visionpilot::wrap_angle(yaw_b - yaw_a)) / (2.0 * kCurvatureBaseline);
        const double v_curve = std::max(c.min_speed_mps, std::sqrt(c.lat_accel_mps2 / std::max(kappa, 1e-4)));
        const double braking_distance = std::max(0.0, x - reaction_distance);
        cap = std::min(cap, std::sqrt(v_curve * v_curve + 2.0 * c.decel_mps2 * braking_distance));
    }
    return cap;
}

double Planner::current_curve_cap(double yaw_rate_rps, double ego_v) const
{
    constexpr double kNone = 1e9;
    constexpr double kMinCurvature = 0.004;   // 1/m, below this (R > 250 m) the driven curvature is ignored
    constexpr double kMaxYawRate = 0.5;       // rad/s, ignore implausible readings
    const CurvePreview& c = curve_preview_;
    if (!c.use_current_curvature || !(c.lat_accel_mps2 > 0.0)
        || !std::isfinite(yaw_rate_rps) || !std::isfinite(ego_v)) return kNone;
    const double kappa = std::min(std::abs(yaw_rate_rps), kMaxYawRate) / std::max(ego_v, 1.0);
    if (!(kappa >= kMinCurvature)) return kNone;
    return std::max(c.min_speed_mps, std::sqrt(c.lat_accel_mps2 / kappa));
}

double Planner::curve_cap(const std::vector<visionpilot::PathPoint>& reference, double ego_v, double yaw_rate_rps) const
{
    return std::min(curve_speed_cap(reference, ego_v), current_curve_cap(yaw_rate_rps, ego_v));
}

namespace {
constexpr double kMaxPredictYawRate = 0.5;   // rad/s, ignore implausible readings
constexpr double kDampingSkipM = 2.0;        // ignore the first metres of the path (irregular start)
constexpr double kDampingBaselineM = 14.0;   // path curvature is fitted over this span
constexpr double kDampingMinBaselineM = 8.0; // shorter visible path: no damping
constexpr double kMaxPlausibleCurvature = 0.012; // 1/m; a larger estimate is treated as a bad fit, no damping
constexpr double kMaxDampingRad = 0.03;      // |damping| cap against a bad yaw-rate sample

// Least-squares y = a + b u + c u^2 (u = x - x0) over the visible path starting kDampingSkipM past its
// first point; kappa = 2c / (1 + b^2)^1.5, left-positive. False on a short path or an implausible fit.
bool estimate_path_curvature(const std::vector<visionpilot::PathPoint>& ref, double& kappa)
{
    const double x0 = ref.front().x_m + kDampingSkipM;
    const double x1 = std::min(ref.back().x_m, x0 + kDampingBaselineM);
    if (x1 - x0 < kDampingMinBaselineM) return false;
    double s[5] = {0, 0, 0, 0, 0}, t[3] = {0, 0, 0};
    int n = 0;
    for (double x = x0; x <= x1 + 1e-9; x += 1.0) {
        double y, yaw;
        if (!visionpilot::path_at_x(ref, x, y, yaw)) continue;
        const double u = x - x0;
        double p = 1.0;
        for (int k = 0; k < 5; ++k) { s[k] += p; p *= u; }
        t[0] += y; t[1] += y*u; t[2] += y*u*u;
        ++n;
    }
    if (n < 8) return false;
    const double det = s[0]*(s[2]*s[4]-s[3]*s[3]) - s[1]*(s[1]*s[4]-s[3]*s[2]) + s[2]*(s[1]*s[3]-s[2]*s[2]);
    if (std::abs(det) < 1e-9) return false;
    const double a_num = t[0]*(s[2]*s[4]-s[3]*s[3]) - s[1]*(t[1]*s[4]-s[3]*t[2]) + s[2]*(t[1]*s[3]-s[2]*t[2]);
    const double b_num = s[0]*(t[1]*s[4]-s[3]*t[2]) - t[0]*(s[1]*s[4]-s[3]*s[2]) + s[2]*(s[1]*t[2]-t[1]*s[2]);
    const double c_num = s[0]*(s[2]*t[2]-t[1]*s[3]) - s[1]*(s[1]*t[2]-t[1]*s[2]) + t[0]*(s[1]*s[3]-s[2]*s[2]);
    (void)a_num;
    const double b = b_num/det, c = c_num/det;
    kappa = 2.0*c/std::pow(1.0 + b*b, 1.5);
    return std::isfinite(kappa) && std::abs(kappa) <= kMaxPlausibleCurvature;
}

// Rear-axle bicycle extrapolation of the front-bumper pose at constant speed and yaw rate.
visionpilot::Pose2D predict_bumper_pose(const visionpilot::Pose2D& p, double v, double yaw_rate,
                                        double rear_axle_offset_m, double t)
{
    const double rx = p.x_m - rear_axle_offset_m*std::cos(p.yaw_rad);
    const double ry = p.y_m - rear_axle_offset_m*std::sin(p.yaw_rad);
    const double mid = p.yaw_rad + 0.5*yaw_rate*t;
    visionpilot::Pose2D out = p;
    out.yaw_rad = p.yaw_rad + yaw_rate*t;
    out.x_m = rx + v*t*std::cos(mid) + rear_axle_offset_m*std::cos(out.yaw_rad);
    out.y_m = ry + v*t*std::sin(mid) + rear_axle_offset_m*std::sin(out.yaw_rad);
    out.stamp_s = p.stamp_s + t;
    return out;
}
} // namespace

Plan Planner::compute_path_plan(const std::vector<visionpilot::PathPoint>& reference,
                               double ego_v, double wheelbase_m, double rear_axle_offset_m,
                               double observed_min_m, bool nearfield_trusted,
                               bool has_cipo, double cipo_v, double cipo_distance,
                               double steering_limit_rad,
                               const visionpilot::Pose2D& ego_pose, double yaw_rate_rps)
{
    trace_ = {};
    if (reference.size()<2) return {-2.0,{0.0,0.0},{}};
    const bool rates_ok = ego_pose.valid && std::isfinite(yaw_rate_rps) && std::isfinite(ego_v);
    std::vector<visionpilot::PathPoint> predicted;
    const std::vector<visionpilot::PathPoint>* path = &reference;
    double observed_min = observed_min_m, predict_dyaw = 0.0;
    if (steer_assist_.predict_s > 0.0 && rates_ok) {
        const double v = std::max(0.0, ego_v);
        const double r = std::clamp(yaw_rate_rps, -kMaxPredictYawRate, kMaxPredictYawRate);
        const auto future = predict_bumper_pose(ego_pose, v, r, rear_axle_offset_m, steer_assist_.predict_s);
        predicted = reference;
        visionpilot::change_path_frame(predicted, ego_pose, future);
        if (predicted.size() >= 2) {
            path = &predicted;
            predict_dyaw = future.yaw_rad - ego_pose.yaw_rad;
            const double advance = (future.x_m-ego_pose.x_m)*std::cos(ego_pose.yaw_rad)
                                 + (future.y_m-ego_pose.y_m)*std::sin(ego_pose.yaw_rad);
            observed_min = std::max(0.0, observed_min_m - advance);
        }
    }
    const auto& ref = *path;
    double target_x=std::clamp(3.0+1.2*std::abs(ego_v),3.0,10.0);
    if (!nearfield_trusted) target_x=std::max(target_x,observed_min+1.0);
    target_x=std::clamp(target_x,ref.front().x_m,ref.back().x_m);
    double target_y=0,yaw=0;
    if (!visionpilot::path_at_x(ref,target_x,target_y,yaw)) return {-2.0,{0.0,0.0},{}};
    const double rear_x=target_x+rear_axle_offset_m;
    const double curvature=2.0*target_y/std::max(1.0,rear_x*rear_x+target_y*target_y);
    double delta_raw=std::atan(wheelbase_m*curvature);
    double damping=0.0, kappa_ref=0.0;
    if (steer_assist_.yaw_damping > 0.0 && rates_ok && estimate_path_curvature(ref, kappa_ref)) {
        damping = std::clamp(steer_assist_.yaw_damping * (yaw_rate_rps - std::max(0.0, ego_v)*kappa_ref),
                             -kMaxDampingRad, kMaxDampingRad);
        delta_raw -= damping;
    }
    const double delta=std::clamp(delta_raw,-steering_limit_rad,steering_limit_rad);
    trace_ = {true,target_x,target_y,rear_x,curvature,delta,yaw,delta_raw,
              predict_dyaw,damping,kappa_ref,rates_ok ? yaw_rate_rps : 0.0};
    if (ref.size() >= 3) {
        trace_.ref_x0 = ref[0].x_m; trace_.ref_y0 = ref[0].y_m;
        trace_.ref_x1 = ref[1].x_m; trace_.ref_y1 = ref[1].y_m;
        trace_.ref_x2 = ref[2].x_m; trace_.ref_y2 = ref[2].y_m;
    }
    const double curve_limit=curve_cap(reference,ego_v,std::isfinite(yaw_rate_rps) ? yaw_rate_rps : 0.0);
    double acceleration=longitudinal_planner.compute_acceleration(
        curvature,ego_v,has_cipo,cipo_v,cipo_distance,curve_limit);
    if (curve_preview_.overspeed_gain_per_s>0.0 && curve_limit<1e8 && ego_v>curve_limit)
        acceleration=std::min(acceleration,-curve_preview_.overspeed_gain_per_s*(ego_v-curve_limit));
    return {acceleration,{delta,delta},{}};
}

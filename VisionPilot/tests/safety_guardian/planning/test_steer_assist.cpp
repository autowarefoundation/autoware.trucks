// Steer assist (pose prediction + yaw-rate damping) tests for Planner::compute_path_plan.
//
//  1. assist off (or no pose) == plain pure pursuit, bit for bit
//  2. prediction anticipates a correction that is already underway
//  3. damping removes steering in proportion to (yaw rate - v * path curvature)
//  4. damping is ~0 when the truck turns exactly as fast as the road
//  5. closed loop on the fitted truck response (12 m/s): plain pure pursuit diverges, the assist decays
#include <planning/planning.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <utility>
#include <vector>

namespace {
constexpr double kWheelbase = 4.411, kRear = 6.074, kLimit = 0.2618;
int failures = 0;

void check(bool ok, const char* what)
{
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}

visionpilot::Pose2D make_pose(double x, double y, double yaw)
{
    visionpilot::Pose2D p;
    p.valid = true; p.stamp_s = 0.0; p.x_m = x; p.y_m = y; p.yaw_rad = yaw;
    return p;
}

// Lane centre = world line y = 0, expressed in the bumper frame of `bumper` (x ahead, y left).
std::vector<visionpilot::PathPoint> lane_path(const visionpilot::Pose2D& bumper)
{
    const auto origin = make_pose(0.0, 0.0, 0.0);
    std::vector<visionpilot::PathPoint> pts;
    for (double dx = 6.0; dx <= 45.0; dx += 0.5) {
        const auto p = visionpilot::change_path_frame(visionpilot::PathPoint{bumper.x_m + dx, 0.0}, origin, bumper);
        if (p.x_m >= 8.0 && p.x_m <= 38.0) pts.push_back(p);
    }
    std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) { return a.x_m < b.x_m; });
    return pts;
}

// Arc of |radius| R in the bumper frame (positive radius = left bend, negative = right bend).
std::vector<visionpilot::PathPoint> arc_path(double radius)
{
    const double r = std::abs(radius), sign = radius < 0.0 ? -1.0 : 1.0;
    std::vector<visionpilot::PathPoint> pts;
    for (double x = 8.0; x <= 38.0; x += 1.0) pts.push_back({x, sign*(r - std::sqrt(r*r - x*x))});
    return pts;
}

double steer(Planner& planner, const std::vector<visionpilot::PathPoint>& path, double v,
             const visionpilot::Pose2D& pose, double yaw_rate)
{
    return planner.compute_path_plan(path, v, kWheelbase, kRear, 8.0, true, false, 16.0, 9999.0,
                                     kLimit, pose, yaw_rate).steering.front();
}

// Closed loop on the fitted truck response at 12 m/s (tau 0.90 s, gain 1.41, wheel gain 0.84,
// 0.20 s command period, 0.10 s residual delay). Returns {peak |bumper offset| in the first 10 s,
// peak in the last 10 s}.
std::pair<double, double> closed_loop(bool assist)
{
    constexpr double v = 12.0, tau = 0.90, gain = 1.41, steer_gain = 0.84, tau_act = 0.05;
    constexpr double dt = 0.01, period = 0.20, delay = 0.10, total = 60.0;
    Planner planner(16.0, kWheelbase);
    if (assist) planner.set_steer_assist({0.45, 0.10});
    double xr = 0.0, yr = 0.05, psi = 0.0, rate = 0.0, wheel = 0.0, applied = 0.0, next_cmd = 0.0;
    std::deque<std::pair<double, double>> queue;
    double first = 0.0, last = 0.0;
    for (int k = 0; k < static_cast<int>(total/dt); ++k) {
        const double t = k*dt;
        const double yb = yr + kRear*std::sin(psi);
        if (t >= next_cmd - 1e-9) {
            next_cmd += period;
            const auto pose = make_pose(xr + kRear*std::cos(psi), yb, psi);
            const auto path = lane_path(pose);
            if (path.size() >= 2) queue.push_back({t + delay, steer(planner, path, v, pose, rate)});
        }
        while (!queue.empty() && queue.front().first <= t + 1e-9) { applied = queue.front().second; queue.pop_front(); }
        wheel += dt*(steer_gain*applied - wheel)/tau_act;
        rate += dt*(gain*v*std::tan(wheel)/kWheelbase - rate)/tau;
        psi += dt*rate;
        yr += dt*v*std::sin(psi);
        xr += dt*v*std::cos(psi);
        const double mag = std::abs(yr + kRear*std::sin(psi));
        if (t < 10.0) first = std::max(first, mag);
        if (t >= total - 10.0) last = std::max(last, mag);
    }
    return {first, last};
}
} // namespace

int main()
{
    const auto pose = make_pose(0.0, 0.5, 0.0);          // 0.5 m left of the lane centre, aligned
    const auto path = lane_path(pose);
    check(path.size() > 10, "lane path built");

    // 1. off / invalid pose == plain pure pursuit
    Planner plain(16.0, kWheelbase);
    const double d_plain = plain.compute_path_plan(path, 12.0, kWheelbase, kRear, 8.0, true, false, 16.0, 9999.0,
                                                   kLimit).steering.front();
    Planner off(16.0, kWheelbase);
    check(steer(off, path, 12.0, pose, -0.1) == d_plain, "assist off with pose+yaw rate equals plain");
    Planner on(16.0, kWheelbase);
    on.set_steer_assist({0.45, 0.10});
    check(on.compute_path_plan(path, 12.0, kWheelbase, kRear, 8.0, true, false, 16.0, 9999.0,
                               kLimit).steering.front() == d_plain, "assist on but no pose equals plain");
    check(on.last_path_plan_trace().predict_dyaw_rad == 0.0 && on.last_path_plan_trace().damping_rad == 0.0,
          "no pose: trace shows no assist");
    check(d_plain < 0.0, "plain steers right toward the centre (offset left)");

    // 2. prediction anticipates a correction already underway (turning right at -0.1 rad/s)
    Planner predict_only(16.0, kWheelbase);
    predict_only.set_steer_assist({0.45, 0.0});
    const double d_pred = steer(predict_only, path, 12.0, pose, -0.1);
    check(d_pred > d_plain, "prediction backs off a correction that is already overshooting");
    check(std::abs(predict_only.last_path_plan_trace().predict_dyaw_rad + 0.045) < 1e-9, "predicted yaw advance = r*T");
    check(steer(predict_only, path, 12.0, pose, 0.0) < 0.0, "zero yaw rate still steers right");

    // 3. damping: aligned on the lane, turning left although the road is straight -> steer right
    const auto centred = make_pose(0.0, 0.0, 0.0);
    const auto straight = lane_path(centred);
    Planner damp(16.0, kWheelbase);
    damp.set_steer_assist({0.0, 0.10});
    const double d_damp = steer(damp, straight, 12.0, centred, 0.10);
    check(std::abs(d_damp + 0.010) < 1e-3, "damping = -Kd * yaw rate on a straight road");
    check(std::abs(damp.last_path_plan_trace().damping_rad - 0.010) < 1e-3, "trace damping");
    check(std::abs(steer(damp, straight, 12.0, centred, 0.0)) < 1e-9, "no yaw rate, no damping");

    // 4. truck turns exactly as fast as the road: damping ~ 0
    const double radius = 200.0, v = 12.0;
    Planner arc(16.0, kWheelbase);
    arc.set_steer_assist({0.0, 0.10});
    steer(arc, arc_path(radius), v, centred, v/radius);
    check(std::abs(arc.last_path_plan_trace().damping_rad) < 2e-3, "damping ~0 when yaw rate matches the road");
    check(std::abs(arc.last_path_plan_trace().kappa_ref - 1.0/radius) < 5e-4, "path curvature estimate");

    // 4b. right bend: curvature negative, damping steers further into the bend while the truck lags
    Planner rb(16.0, kWheelbase);
    rb.set_steer_assist({0.0, 0.10});
    steer(rb, arc_path(-radius), v, centred, 0.0);
    check(rb.last_path_plan_trace().kappa_ref < -0.003 && rb.last_path_plan_trace().kappa_ref > -0.007,
          "right bend: kappa_ref ~ -1/R");
    check(rb.last_path_plan_trace().damping_rad > 0.003 && rb.last_path_plan_trace().damping_rad < 0.009,
          "right bend, truck not yet turning: damping steers into the bend");

    // 4c. irregular start of the path (two points 3 cm apart, 10 cm sideways) must not corrupt the estimate
    auto kinked = arc_path(-radius);
    kinked.insert(kinked.begin() + 1, visionpilot::PathPoint{kinked[0].x_m + 0.03, kinked[0].y_m + 0.10});
    steer(rb, kinked, v, centred, 0.0);
    check(std::abs(rb.last_path_plan_trace().kappa_ref + 1.0/radius) < 0.002, "irregular start: kappa_ref unaffected");
    // straight road with a noisy first segment: no phantom curvature
    auto noisy = lane_path(centred);
    noisy.insert(noisy.begin() + 1, visionpilot::PathPoint{noisy[0].x_m + 0.02, noisy[0].y_m - 0.08});
    steer(rb, noisy, v, centred, 0.0);
    check(std::abs(rb.last_path_plan_trace().kappa_ref) < 0.001, "straight with noisy start: kappa_ref ~ 0");

    // 5. closed loop
    const auto base = closed_loop(false);
    const auto assisted = closed_loop(true);
    std::printf("closed loop 12 m/s: plain first10s %.3f last10s %.3f | assist first10s %.3f last10s %.3f\n",
                base.first, base.second, assisted.first, assisted.second);
    check(base.second > 3.0*base.first, "plain pure pursuit diverges at 12 m/s on the fitted response");
    check(assisted.second < 0.25*assisted.first, "assist decays at 12 m/s");

    if (failures == 0) std::printf("steer_assist: all checks passed\n");
    return failures == 0 ? 0 : 1;
}

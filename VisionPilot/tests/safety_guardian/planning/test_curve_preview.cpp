// Look-ahead curve speed limit from the visible reference path.
#include <planning/planning.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using visionpilot::PathPoint;
static void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }

// Local path (x forward, y left): straight until `start`, then a constant-radius arc (left if radius>0).
static std::vector<PathPoint> path(double radius, double start, double noise = 0.0, double end = 38.0)
{
    std::vector<PathPoint> p;
    unsigned s = 7;
    for (double x = -10.0; x <= end + 1e-9; x += 0.5) {
        double y = 0.0;
        if (radius != 0.0 && x > start) {
            const double d = x - start, r = std::abs(radius);
            y = (r - std::sqrt(std::max(0.0, r * r - d * d))) * (radius > 0 ? 1.0 : -1.0);
        }
        s = 1664525u * s + 1013904223u;
        y += noise * (static_cast<double>(s % 2001) / 1000.0 - 1.0);
        p.push_back({x, y});
    }
    return p;
}

int main()
{
    try {
        Planner::CurvePreview on; on.lat_accel_mps2 = 0.2 * 9.81;
        Planner planner(16.0, 5.8, 5.0);
        // Off by default: no cap whatever the path looks like.
        check(planner.curve_speed_cap(path(54.0, 12.0), 15.0) > 1e8, "disabled preview produced a cap");
        planner.set_curve_preview(on);
        // Straight road and a noisy straight road: no meaningful cap for a 16 m/s target.
        check(planner.curve_speed_cap(path(0.0, 0.0), 15.0) > 100.0, "straight road capped");
        check(planner.curve_speed_cap(path(0.0, 0.0, 0.03), 15.0) > 16.0, "path noise (3 cm) caps a straight road");
        // Constant arc starting at x = 12: limit tracks sqrt(a/kappa) plus the braking allowance.
        for (double radius : {80.0, 54.0, 30.0}) {
            const double v_curve = std::sqrt(on.lat_accel_mps2 * std::abs(radius));
            const double cap = planner.curve_speed_cap(path(radius, 12.0), 0.0);
            check(cap >= v_curve - 0.4, "cap below the curve speed");
            check(cap <= std::sqrt(v_curve * v_curve + 2.0 * on.decel_mps2 * 36.0) + 0.1, "cap above the farthest allowance");
            check(std::abs(cap - planner.curve_speed_cap(path(-radius, 12.0), 0.0)) < 1e-6, "left and right bends differ");
        }
        // The 2026-11-02 case: R~80 m bend whose start is about 12-15 m ahead, entered at 14.9 m/s.
        check(planner.curve_speed_cap(path(80.0, 14.0), 14.9) < 14.9, "does not slow before the bend at 14.9 m/s");
        check(planner.curve_speed_cap(path(80.0, 14.0), 14.9) > 12.0, "asks for an abrupt stop");
        // Farther bends allow more speed now; the cap never rises as the bend gets closer.
        double previous = 1e9;
        for (double start : {36.0, 30.0, 24.0, 18.0, 12.0, 6.0, 0.0}) {
            const double cap = planner.curve_speed_cap(path(54.0, start), 15.0);
            check(cap <= previous + 1e-9, "cap increased while a bend got closer");
            previous = cap;
        }
        // Curvature beyond max_m is not considered; a bend that begins only in the last metres is ignored.
        check(planner.curve_speed_cap(path(30.0, 36.5), 15.0) > 20.0, "bend beyond the preview window slowed a 16 m/s target");
        // Short visible path: no guess.
        check(planner.curve_speed_cap(path(30.0, 5.0, 0.0, 14.0), 10.0) > 1e8, "short path produced a cap");
        check(planner.curve_speed_cap({}, 10.0) > 1e8, "empty path produced a cap");
        // Floor: a hairpin never asks for less than min_speed.
        check(planner.curve_speed_cap(path(5.0, 0.0), 10.0) >= on.min_speed_mps - 1e-9, "cap below the floor");
        // Latency: higher ego speed shortens the available braking distance, so the cap does not rise with speed.
        check(planner.curve_speed_cap(path(54.0, 20.0), 16.0) <= planner.curve_speed_cap(path(54.0, 20.0), 2.0) + 1e-9,
              "latency allowance wrong");

        // End to end through compute_path_plan.
        Planner legacy(16.0, 5.8, 5.0), preview(16.0, 5.8, 5.0); preview.set_curve_preview(on);
        const auto run = [&](Planner& p, const std::vector<PathPoint>& path_in, double v) {
            return p.compute_path_plan(path_in, v, 4.4, 6.0, 8.0, true, false, 16.0, 9999.0, 0.26).acceleration;
        };
        check(std::abs(run(legacy, path(0.0, 0.0), 14.0) - run(preview, path(0.0, 0.0), 14.0)) < 1e-9, "straight-road acceleration changed");
        check(std::abs(run(legacy, path(80.0, 30.0), 6.0) - run(preview, path(80.0, 30.0), 6.0)) < 1e-9, "slow speed acceleration changed by a far bend");
        const double before = run(legacy, path(54.0, 14.0), 15.0), after = run(preview, path(54.0, 14.0), 15.0);
        check(after < before, "a nearby bend did not reduce the requested acceleration");
        check(run(preview, path(54.0, 14.0), 9.0) > -0.2, "already slow enough but still braking");
        // Read-only steering trace: carries exactly the values the planner used and never alters the plan.
        {
            Planner a(16.0, 5.8, 5.0), b(16.0, 5.8, 5.0);
            const auto ref = path(80.0, 5.0);
            const auto plan_a = a.compute_path_plan(ref, 12.0, 4.4, 6.0, 8.0, true, false, 16.0, 9999.0, 0.26);
            const auto plan_b = b.compute_path_plan(ref, 12.0, 4.4, 6.0, 8.0, true, false, 16.0, 9999.0, 0.26);
            (void)b.last_path_plan_trace();
            check(plan_a.steering.front() == plan_b.steering.front() && plan_a.acceleration == plan_b.acceleration,
                  "reading the trace changed the plan");
            const auto& tr = a.last_path_plan_trace();
            check(tr.valid, "trace not valid after a plan");
            check(std::abs(tr.delta_rad - plan_a.steering.front()) < 1e-12, "trace delta differs from the command");
            check(std::abs(tr.target_x_m - 10.0) < 1e-9, "target_x wrong (3+1.2*12 clamps to 10)");
            check(std::abs(tr.rear_x_m - (tr.target_x_m + 6.0)) < 1e-9, "rear_x not target_x + rear offset");
            const double curvature = 2.0 * tr.target_y_m / (tr.rear_x_m * tr.rear_x_m + tr.target_y_m * tr.target_y_m);
            check(std::abs(tr.curvature - curvature) < 1e-12, "trace curvature differs from the formula");
            check(std::abs(tr.clamp_unsaturated_delta_rad - std::atan(4.4 * curvature)) < 1e-12, "unclamped delta wrong");
            Planner c(16.0, 5.8, 5.0);
            c.compute_path_plan(path(8.0, 0.0), 6.0, 4.4, 6.0, 8.0, true, false, 16.0, 9999.0, 0.01);
            check(std::abs(c.last_path_plan_trace().delta_rad) <= 0.01 + 1e-12 && std::abs(c.last_path_plan_trace().clamp_unsaturated_delta_rad) > 0.01,
                  "saturation not visible in the trace");
            c.compute_path_plan({}, 6.0, 4.4, 6.0, 8.0, true, false, 16.0, 9999.0, 0.26);
            check(!c.last_path_plan_trace().valid, "stale trace after a failed plan");
        }
        std::cout << "Curve preview passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}

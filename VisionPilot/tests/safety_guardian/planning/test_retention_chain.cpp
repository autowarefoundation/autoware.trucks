// End-to-end replay: the fusion's real output drives the real TruckSafety state
// machine through the bend-entrance window collapse (see test_path_retention).
#include "retention_support.hpp"
#include <planning/truck_safety.hpp>
#include <algorithm>
#include <iostream>

using namespace retention_test;
using Mode = TruckSafety::Mode;

namespace {
struct Chain {
    Rig rig;
    TruckSafety safety;
    TruckSafety::Decision decision{Mode::Stopped, "startup", 0};
    double speed = 0.0, clock0 = 100.0, travelled = 0.0;
    explicit Chain(float ratio, const TruckSafetyConfig& cfg) : rig(ratio), safety(cfg)
    {
        // The simulated truck drives straight, so the road it follows is straight too.
        g_slope = 0.0; g_quad = 0.0;
        // Bring the state machine to NORMAL on a healthy synthetic path first.
        for (int i = 0; i < 300 && decision.mode != Mode::Normal; ++i) {
            TruckSafety::Input in = base_input();
            in.now_s = 0.1 * i;
            decision = safety.update(in);
        }
        require(decision.mode == Mode::Normal, "state machine did not reach NORMAL");
        speed = 1.9;
        for (int i = 0; i < 40; ++i) step(7.7, 20.5, 0.0, false);   // fusion warm-up with history
        require(decision.mode == Mode::Normal, "healthy driving left NORMAL during warm-up");
    }
    static TruckSafety::Input base_input()
    {
        TruckSafety::Input in;
        in.path_valid = in.telemetry_valid = in.recovery_path_valid = true;
        in.reference_tracking = true; in.reference_aligned = true;
        in.telemetry_age_s = 0.0; in.clearance_m = 100.0; in.path_steering_valid = true;
        return in;
    }
    // Returns the estimate; applies the speed cap instantly (a simple plant).
    LateralFusionEstimate step(double xa, double xb, double shift, bool limit_speed = true)
    {
        const auto e = rig.step(xa, xb, shift, speed);
        travelled += speed * 0.2;
        TruckSafety::Input in = base_input();
        in.now_s = clock0 + rig.t; in.speed_mps = speed;
        in.cte_m = -e.cte_m; in.epsi_rad = -e.yaw_rad; in.curvature = e.curvature;
        in.lane_error_trusted = e.nearfield_trusted;
        in.path_valid = e.path_valid && e.valid;
        in.path_retained = retained_path_flag(true, true, in.path_valid, e.path_retained);
        in.recovery_path_valid = in.path_valid && e.path_inliers >= 12 && e.path_inliers >= .6 * e.path_points
            && e.path_x_max_m - e.path_x_min_m >= 5.0 && e.path_x_min_m <= 25.0;
        in.path_cte_m = -e.raw_cte_m; in.path_epsi_rad = -e.raw_yaw_rad;
        decision = safety.update(in);
        if (limit_speed) speed = std::min(speed, decision.speed_cap_mps);
        return e;
    }
};

TruckSafetyConfig safety_config(bool retain)
{
    TruckSafetyConfig c; c.enabled = true; c.path_loss_grace_s = 1.2;
    if (retain) { c.path_retain_s = 10.0; c.path_retain_distance_m = 12.0; c.path_retain_speed_mps = 0.8; }
    return c;
}
}  // namespace

int main()
{
    try {
        // A. Retention off: the collapse + 3 m jump stops the truck within ~2 s.
        {
            Chain c(0.f, safety_config(false));
            int frame = 0;
            while (frame < 40 && c.decision.mode != Mode::Stopped) { c.step(8.2, 12.4, 3.0); ++frame; }
            require(c.decision.mode == Mode::Stopped, "baseline did not reproduce the stop");
            require(frame <= 10, "baseline stop came later than expected (" + std::to_string(frame) + " frames)");
            std::cout << "A baseline: stopped after " << frame << " frames (" << c.decision.reason
                      << "), travelled " << c.travelled << " m\n";
        }
        // B. Guard + retention on, model stays wrong: truck keeps crawling until the
        //    wrong candidate is adopted (~3 s), then the lane-error stop applies.
        {
            Chain c(0.5f, safety_config(true));
            const double start = c.travelled;
            int frame = 0;
            while (frame < 60 && c.decision.mode != Mode::Stopped) { c.step(8.2, 12.4, 3.0); ++frame; }
            require(c.decision.mode == Mode::Stopped, "persistent wrong path never stopped the truck");
            require(frame >= 14, "retention gave the model too little time (" + std::to_string(frame) + " frames)");
            require(c.travelled - start < 12.5, "retention exceeded its distance bound");
            std::cout << "B persistent wrong path: held " << frame << " frames, crawled "
                      << c.travelled - start << " m, stopped by " << c.decision.reason << '\n';
        }
        // C. Guard + retention on, model recovers after 2 s: the truck never stops.
        {
            Chain c(0.5f, safety_config(true));
            for (int k = 0; k < 10; ++k) {
                c.step(8.2, 12.4, 3.0);
                require(c.decision.mode != Mode::Stopped, "stopped although the path was retained");
            }
            for (int k = 0; k < 40; ++k) {
                c.step(7.7, 20.5, 0.0);
                require(c.decision.mode != Mode::Stopped, "stopped after the model returned to the true path");
            }
            require(c.decision.mode == Mode::Normal, "did not return to NORMAL after the model recovered");
            std::cout << "C model recovers: never stopped, back to NORMAL\n";
        }
        // D. Persistent collapse without a jump (weak_geometry every frame): the
        //    time bound ends retention and the truck stops as before.
        {
            Chain c(0.5f, safety_config(true));
            const double t0 = c.rig.t, d0 = c.travelled;
            double stop_after = -1.0, max_speed_after_grace = 0.0;
            for (int k = 0; k < 80 && stop_after < 0; ++k) {
                c.step(8.2, 11.9, 0.0);
                if (c.rig.t - t0 > 1.4) max_speed_after_grace = std::max(max_speed_after_grace, c.speed);
                if (c.decision.mode == Mode::Stopped) stop_after = c.rig.t - t0;
            }
            require(stop_after > 9.0 && stop_after < 11.5, "retention time bound off: " + std::to_string(stop_after));
            require(c.travelled - d0 < 12.5, "retention exceeded its distance bound");
            require(max_speed_after_grace <= 0.8 + 1e-9, "retained crawl exceeded its speed");
            std::cout << "D persistent collapse: stopped after " << stop_after << " s, crawled "
                      << c.travelled - d0 << " m (" << c.decision.reason << ")\n";
        }
        std::cout << "Fusion-to-safety retention chain passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

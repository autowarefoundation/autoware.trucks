// Shared synthetic scene for the path-retention tests: the truck homography,
// a straight-driving pose model and a generator for AutoSteer waypoints that
// land on a chosen world path inside a chosen visible window.
#pragma once
#include <fusion/lateral_fusion.hpp>
#include <opencv2/core.hpp>
#include <cmath>
#include <stdexcept>
#include <string>

namespace retention_test {

using visionpilot::fusion::LateralFusion;
using visionpilot::fusion::LateralFusionEstimate;

inline void require(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }

// H_truck.yaml composed with the pipeline's 1024x512 crop/scale (top crop 320, 1.875).
inline cv::Mat truck_h_resized()
{
    cv::Mat h = (cv::Mat_<double>(3, 3) << 0.0, 7.3462207050981325e-04, -2.2708424705265838e+01,
                 1.0799067870527748e-02, 0.0, -1.0367105155706636e+01,
                 0.0, -2.8517258891617749e-03, 1.0);
    cv::Mat t = (cv::Mat_<double>(3, 3) << 1.875, 0, 0, 0, 1.875, 320, 0, 0, 1);
    return h * t;
}

// World path; the quadratic term and slope can be zeroed for a straight road.
inline double g_slope = 0.02, g_quad = 1.0 / 600.0;
inline double world_path(double x) { return -0.25 - g_slope * x - g_quad * x * x; }

// Model output whose waypoints project onto world_path(+shift) for x in [xa,xb] (local metres).
inline visionpilot::models::AutoSteerOutput frame(double pose_x, double xa, double xb, double shift)
{
    visionpilot::models::AutoSteerOutput out;
    out.valid = true;
    for (int i = 0; i < 64; ++i) {
        const double v = i * 511.0 / 63.0, vp = 1.875 * v + 320.0;
        const double d = 1.0 - 2.8517258891617749e-03 * vp;
        if (d >= -1e-3) continue;
        const double x = (7.3462207050981325e-04 * vp - 2.2708424705265838e+01) / d;
        if (x < xa || x > xb) continue;
        const double y = world_path(x + pose_x) + shift;
        const double up = (y * d + 1.0367105155706636e+01) / 1.0799067870527748e-02;
        const double xp = up / 1.875 / 1024.0;
        if (xp < 0.0 || xp > 1.0) continue;
        out.xp[i] = static_cast<float>(xp);
        out.h_vector[i] = 1.f;
    }
    return out;
}

struct Rig {
    LateralFusion fusion;
    double t = 0.0, px = 0.0;
    explicit Rig(float ratio, float collapse_stable = 3.f) : fusion([&] {
        LateralFusion::Config c;
        c.robust_path = true; c.reference_x_m = 0; c.max_observed_range_m = 45.f;
        c.near_line_span_m = 12.f; c.temporal_jump_threshold_m = 1.2f;
        c.temporal_candidate_delta_m = .35f; c.temporal_candidate_stable_s = .40f;
        c.window_collapse_ratio = ratio; c.collapse_candidate_stable_s = collapse_stable;
        return c; }())
    {
        fusion.set_H(truck_h_resized());
    }
    visionpilot::Pose2D advance(double speed)
    {
        t += 0.2; px += speed * 0.2;
        return {true, t, px, 0.0, 0.0};
    }
    LateralFusionEstimate step(double xa, double xb, double shift, double speed = 1.9)
    {
        const auto pose = advance(speed);
        return fusion.update(frame(pose.x_m, xa, xb, shift), {}, 0.2f, pose);
    }
    LateralFusionEstimate warm(double xa = 7.7, double xb = 20.5, int frames = 60)
    {
        LateralFusionEstimate last;
        for (int i = 0; i < frames; ++i) last = step(xa, xb, 0.0);
        return last;
    }
};

inline double local_y(const LateralFusionEstimate& e, double x)
{
    double y = 0, yaw = 0;
    require(visionpilot::path_at_x(e.reference, x, y, yaw), "reference does not cover requested x");
    return y;
}

}  // namespace retention_test

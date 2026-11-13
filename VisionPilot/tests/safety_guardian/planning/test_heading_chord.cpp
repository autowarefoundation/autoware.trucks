// Path heading by chord (epsi): robust to near-duplicate samples near x = 0 (the 2026-11-05 junction spikes).
#include <common/reference_path.hpp>
#include <fusion/lateral_fusion.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using visionpilot::PathPoint;
static void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }

static std::vector<PathPoint> line(double slope, double x0 = -10.0, double x1 = 38.0, double step = 0.5)
{
    std::vector<PathPoint> p;
    for (double x = x0; x <= x1 + 1e-9; x += step) p.push_back({x, slope * x});
    return p;
}

static void sort_by_x(std::vector<PathPoint>& p)
{
    std::sort(p.begin(), p.end(), [](const auto& a, const auto& b) { return a.x_m < b.x_m; });
}

int main()
{
    try {
        double yaw = 0.0;
        // Straight and sloped lines: the chord is the line's own angle.
        check(visionpilot::path_heading_chord(line(0.0), 0.0, yaw) && std::abs(yaw) < 1e-12, "straight line heading");
        check(visionpilot::path_heading_chord(line(0.1), 0.0, yaw) && std::abs(yaw - std::atan(0.1)) < 1e-12, "sloped line heading");

        // The failure: two samples 2 cm apart in x and 8 cm in y around x = 0.
        auto bad = line(0.0);
        bad.push_back({-0.01, -0.04});
        bad.push_back({0.01, 0.04});
        sort_by_x(bad);
        double y = 0.0, pair = 0.0;
        check(visionpilot::path_at_x(bad, 0.0, y, pair), "path_at_x failed");
        check(pair > 1.0, "the adjacent-pair heading no longer reproduces the spike");          // ~1.33 rad
        yaw = 9.0;
        check(visionpilot::path_heading_chord(bad, 0.0, yaw) && std::abs(yaw) < 0.02, "chord heading follows the spike");

        // 1 cm of noise on every sample: the chord stays within ~0.01 rad, the pair heading does not.
        auto noisy = line(0.0);
        unsigned s = 11;
        for (auto& pt : noisy) { s = 1664525u * s + 1013904223u; pt.y_m += 0.01 * (static_cast<double>(s % 2001) / 1000.0 - 1.0); }
        check(visionpilot::path_heading_chord(noisy, 0.0, yaw) && std::abs(yaw) < 0.012, "chord too noisy on a noisy path");

        // Near the start of the path: shorter chords, then a one-sided chord; never an extrapolation.
        check(visionpilot::path_heading_chord(line(0.1, 1.0, 38.0), 2.0, yaw) && std::abs(yaw - std::atan(0.1)) < 1e-12, "shorter chord near the start");
        check(visionpilot::path_heading_chord(line(0.1, 0.0, 38.0), 0.0, yaw) && std::abs(yaw - std::atan(0.1)) < 1e-12, "one-sided chord at the start");
        yaw = 5.0;
        check(!visionpilot::path_heading_chord(line(0.1, 3.0, 38.0), 0.0, yaw) && yaw == 5.0, "extrapolated a heading outside the path");
        check(!visionpilot::path_heading_chord({}, 0.0, yaw) && yaw == 5.0, "empty path gave a heading");

        // End to end: rebase_reference() recomputes cte/epsi through extract_geometry().
        visionpilot::fusion::LateralFusionEstimate est;
        est.reference = bad;
        est.reference_pose = visionpilot::Pose2D{true, 0.0, 10.0, 5.0, 0.3};
        visionpilot::fusion::rebase_reference(est, est.reference_pose);
        check(est.valid, "estimate not valid after rebase");
        check(std::abs(est.yaw_rad) < 0.02, "fused heading (epsi) still spikes");
        check(est.yaw_pair_rad > 1.0, "diagnostic pair heading not recorded");
        check(std::abs(est.raw_yaw_rad - est.yaw_rad) < 1e-6, "raw heading should follow the same chord when there is no raw path");

        // A clean path: chord and pair agree, so nothing changes in the normal case.
        visionpilot::fusion::LateralFusionEstimate clean;
        clean.reference = line(0.05);
        clean.reference_pose = visionpilot::Pose2D{true, 0.0, 0.0, 0.0, 0.0};
        visionpilot::fusion::rebase_reference(clean, clean.reference_pose);
        check(std::abs(clean.yaw_rad - clean.yaw_pair_rad) < 1e-6, "chord and pair differ on a clean straight path");
        std::cout << "heading chord checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}

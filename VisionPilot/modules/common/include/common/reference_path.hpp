#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace visionpilot {

struct Pose2D {
    bool valid = false;
    double stamp_s = -1.0;
    double x_m = 0.0, y_m = 0.0, yaw_rad = 0.0;
};

struct PathPoint {
    double x_m = 0.0, y_m = 0.0;
};

inline double wrap_angle(double angle)
{
    return std::atan2(std::sin(angle), std::cos(angle));
}

// All local paths use the front-bumper origin, x forward and y left.
inline PathPoint change_path_frame(PathPoint p, const Pose2D& from, const Pose2D& to)
{
    const double wx = from.x_m + std::cos(from.yaw_rad)*p.x_m - std::sin(from.yaw_rad)*p.y_m;
    const double wy = from.y_m + std::sin(from.yaw_rad)*p.x_m + std::cos(from.yaw_rad)*p.y_m;
    const double dx = wx-to.x_m, dy = wy-to.y_m;
    return {std::cos(to.yaw_rad)*dx + std::sin(to.yaw_rad)*dy,
           -std::sin(to.yaw_rad)*dx + std::cos(to.yaw_rad)*dy};
}

inline void change_path_frame(std::vector<PathPoint>& points, const Pose2D& from, const Pose2D& to)
{
    if (!from.valid || !to.valid) return;
    for (auto& p : points) p = change_path_frame(p, from, to);
    std::sort(points.begin(), points.end(), [](const auto& a, const auto& b) { return a.x_m < b.x_m; });
}

// Interpolate inside the represented interval only. No implicit extrapolation.
inline bool path_at_x(const std::vector<PathPoint>& points, double x, double& y, double& yaw)
{
    if (points.size() < 2 || x < points.front().x_m || x > points.back().x_m) return false;
    auto hi = std::lower_bound(points.begin(), points.end(), x,
        [](const auto& p, double value) { return p.x_m < value; });
    if (hi == points.begin()) ++hi;
    if (hi == points.end()) --hi;
    const auto& a = *(hi-1);
    const auto& b = *hi;
    const double dx = b.x_m-a.x_m;
    if (dx < 1e-5) return false;
    y = a.y_m + (b.y_m-a.y_m)*(x-a.x_m)/dx;
    yaw = std::atan2(b.y_m-a.y_m, dx);
    return std::isfinite(y) && std::isfinite(yaw);
}

// Heading from a chord around x: atan2(y(x+h) - y(x-h), 2h), using the interpolated y only.  path_at_x()'s own
// yaw is the angle of the two neighbouring samples, which blows up when two samples are very close in x and
// differ a little in y (a fused path mixes history and new points near x = 0).  A chord of a few metres does not.
// Tries h, h/2, h/4, then a one-sided chord [x, x+h], and leaves `yaw` untouched when none is available.
inline bool path_heading_chord(const std::vector<PathPoint>& points, double x, double& yaw, double half = 2.0)
{
    double ya, yb, unused;
    for (double h = half; h >= 0.25*half - 1e-12; h *= 0.5) {
        if (path_at_x(points, x - h, ya, unused) && path_at_x(points, x + h, yb, unused)) {
            const double value = std::atan2(yb - ya, 2.0*h);
            if (std::isfinite(value)) { yaw = value; return true; }
        }
    }
    if (path_at_x(points, x, ya, unused) && path_at_x(points, x + half, yb, unused)) {
        const double value = std::atan2(yb - ya, half);
        if (std::isfinite(value)) { yaw = value; return true; }
    }
    return false;
}

} // namespace visionpilot

// The free-road acceleration scale must not change car-following behaviour.
#include <planning/longitudinal_planning.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

static void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }

int main()
{
    try {
        LongitudinalPlanner::Config legacy; legacy.speed_limit = 16.0;
        LongitudinalPlanner::Config fast = legacy; fast.a_free = 5.0;
        LongitudinalPlanner a(legacy), b(fast);
        const double far = 9999.0;
        // Free road: scale applies, taper to the limit stays IDM-shaped.
        check(std::abs(a.compute_acceleration(0, 0.0, false, 16.0, far) - 1.5) < 1e-9, "legacy standstill accel");
        check(std::abs(b.compute_acceleration(0, 0.0, false, 16.0, far) - 5.0) < 1e-9, "free-road accel not scaled");
        const double v = 12.0, taper = 1.0 - std::pow(v / 16.0, 4.0);
        check(std::abs(b.compute_acceleration(0, v, false, 16.0, far) - 5.0 * taper) < 1e-9, "taper shape changed");
        check(std::abs(b.compute_acceleration(0, 16.0, false, 16.0, far)) < 1e-9, "accel not zero at the limit");
        // Close lead vehicle (interaction >= 1): identical to the legacy planner.
        for (double gap : {3.0, 6.0, 10.0}) {
            const double legacy_a = a.compute_acceleration(0, 8.0, true, 3.0, gap);
            const double scaled_a = b.compute_acceleration(0, 8.0, true, 3.0, gap);
            const double s_star = 2.0 + std::max(0.0, 8.0 * 1.5 + 8.0 * 5.0 / (2.0 * std::sqrt(1.5 * 3.0)));
            if (std::pow(s_star / gap, 2.0) >= 1.0)
                check(std::abs(legacy_a - scaled_a) < 1e-9, "close-lead braking changed");
            if (legacy_a < 0.0) check(scaled_a <= 0.0, "scale made the truck accelerate towards a lead it should brake for");
        }
        // Far lead (interaction ~ 0) behaves like a free road.
        check(std::abs(b.compute_acceleration(0, 0.0, true, 3.0, 150.0) - b.compute_acceleration(0, 0.0, false, 3.0, far)) < 0.2,
              "far lead should be nearly free-road");
        // Braking is never amplified: above the speed or curvature limit the request equals the legacy one.
        for (double speed : {13.0, 14.9, 16.5}) {
            for (double kappa : {0.0, 0.0102, 0.0194, 0.03}) {
                const double l = a.compute_acceleration(kappa, speed, false, 16.0, far);
                const double s = b.compute_acceleration(kappa, speed, false, 16.0, far);
                if (l < 0.0) check(std::abs(l - s) < 1e-9, "scaled planner brakes harder than the legacy one");
                else check(s >= l - 1e-9, "scaled planner accelerates less than the legacy one");
            }
        }
        check(std::abs(b.compute_acceleration(0.0102, 14.88, false, 16.0, far) - a.compute_acceleration(0.0102, 14.88, false, 16.0, far)) < 1e-9,
              "2026-11-02 bend-entry case: -1.53 m/s^2 instead of the legacy value");
        // Curvature speed limit still applies (mu*g/kappa).
        check(b.compute_acceleration(0.0125, 14.0, false, 16.0, far) < 0.0, "curve speed limit lost");
        std::cout << "Free-road acceleration scale passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}

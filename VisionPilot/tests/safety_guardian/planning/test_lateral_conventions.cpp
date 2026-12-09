#include <fusion/lateral_fusion.hpp>
#include <planning/planning.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool ok, const char* message)
{
    if (!ok) throw std::runtime_error(message);
}

// Independent pinhole-like test projection: image right -> vehicle right,
// image bottom -> near ground. Feed pixel waypoints through the real fusion.
visionpilot::fusion::LateralFusionEstimate observe_path(double a, double b, double c,
                                                       bool ego_reference = false)
{
    visionpilot::fusion::LateralFusion::Config config;
    config.meas_noise_cte_m = 1e-6f;
    config.meas_noise_yaw_rad = 1e-6f;
    config.meas_noise_curv_path = 1e-7f;
    config.reference_x_m = ego_reference ? 0.0f : -1.0f;
    visionpilot::fusion::LateralFusion fusion(config);
    fusion.set_H((cv::Mat_<double>(3, 3) <<
        0.0, -0.1, 51.2,
        -0.01, 0.0, 5.12,
        0.0, 0.0, 1.0));

    visionpilot::models::AutoSteerOutput pixels;
    pixels.valid = true;
    for (int i = 0; i < 64; ++i) {
        const double v = i * 511.0 / 63.0;
        const double x = 0.1 * (512.0 - v);
        const double path_left = a * x * x + b * x + c;
        const double u = 512.0 - path_left / 0.01;
        if (x >= 3.0 && x <= 25.0 && u >= 0.0 && u < 1024.0) {
            pixels.xp[i] = static_cast<float>(u / 1024.0);
            pixels.h_vector[i] = 1.0f;
        }
    }
    return fusion.update(pixels, {});
}

void check_path(const char* label, double a, double b, double c, int turn)
{
    const auto path = observe_path(a, b, c);
    require(path.valid && path.path_valid, "Synthetic image path was rejected");
    // Same boundary as the application: path-minus-ego -> ego-minus-path.
    const double cte = -path.cte_m;
    const double epsi = -path.yaw_rad;
    Planner planner(3.0, 5.8);
    const auto plan = planner.compute_plan(cte, epsi, path.curvature,
                                           3.0, false, 3.0, 150.0);
    require(plan.steering.size() >= 2, "Missing steering sequence");
    const double delta = plan.steering[1]; // Matches vision_pilot.cpp.
    require(std::isfinite(delta) && delta * turn > 1e-5,
            "Steering points away from the image path");
    if (a != 0.0)
        require(path.curvature * turn > 0.0, "Curvature sign disagrees with the bend");
    if (std::abs(cte) > 0.5) {
        const auto expected = cte > 0.0 ? Warning::LLDW : Warning::RLDW;
        require(std::find(plan.warnings.begin(), plan.warnings.end(), expected)
                    != plan.warnings.end(), "Lane departure warning has the wrong side");
    }
    std::cout << label << ": path_left=" << path.cte_m
              << " ego_cte=" << cte << " ego_epsi=" << epsi
              << " kappa_left=" << path.curvature
              << " steer_left=" << delta << '\n';
}

} // namespace

int main()
{
    try {
        check_path("path left", 0.0, 0.0, 1.0, +1);
        check_path("path right", 0.0, 0.0, -1.0, -1);
        check_path("path heading left", 0.0, 0.1, 0.0, +1);
        check_path("path heading right", 0.0, -0.1, 0.0, -1);
        check_path("left bend", 0.005, 0.0, 0.0, +1);
        check_path("right bend", -0.005, 0.0, 0.0, -1);
        const auto curve_at_ego = observe_path(0.005, 0.0, 0.0, true);
        require(curve_at_ego.path_valid && curve_at_ego.path_x_min_m > 3.0,
                "Ego-reference path fit failed");
        require(std::abs(curve_at_ego.raw_cte_m) < 1e-3
                    && std::abs(curve_at_ego.raw_yaw_rad) < 1e-3,
                "A centered bend became a false ego tracking error");
        const auto rejected_offset = observe_path(0.0, 0.0, 3.3, true);
        require(!rejected_offset.path_valid
                    && std::string(rejected_offset.path_reason) == "excessive_cte"
                    && rejected_offset.path_inliers >= 12,
                "Rejected fit lost its diagnostic reason and inlier count");
        visionpilot::fusion::LateralFusion no_model;
        require(std::string(no_model.update({}, {}).path_reason) == "model_invalid",
                "Invalid model output did not explain path rejection");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

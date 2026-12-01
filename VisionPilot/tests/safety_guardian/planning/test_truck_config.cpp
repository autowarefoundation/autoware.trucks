#include <config/vision_pilot_config.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv)
{
    if (argc != 2) return 2;
    const auto previous = std::filesystem::current_path();
    const auto temporary = std::filesystem::temp_directory_path()
        / ("vp_truck_config_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    int result = 0;
    try {
        std::filesystem::create_directories(temporary / "config");
        std::filesystem::copy_file(argv[1], temporary / "config/vision_pilot.conf");
        std::ofstream(temporary / "config/vision_pilot_ros2.conf");
        std::filesystem::current_path(temporary);
        const auto config = load_vision_pilot_config();
        if (!config.truck_safety.enabled || config.inference.reference_x_m != 0.0f
            || config.engine.cpu_intra_op_threads != 8
            || !config.inference.robust_path
            || config.truck_safety.recovery_speed_mps != 0.4
            || config.truck_safety.recovery_cte_m != 2.8
            || config.truck_safety.recovery_large_error_speed_mps != 0.25
            || config.truck_safety.path_loss_grace_s != 1.2
            || config.truck_safety.recovery_path_grace_s != 0.8
            || config.truck_safety.path_hold_decel_mps2 != 0.5)
            throw std::runtime_error("Truck configuration was not loaded");
        if (config.truck_safety.path_retain_s != 0.0 || config.inference.window_collapse_ratio != 0.f)
            throw std::runtime_error("Path retention must be off unless the configuration enables it");
        {
            const auto write = [&](const std::string& extra) {
                std::filesystem::copy_file(argv[1], "config/vision_pilot.conf",
                                           std::filesystem::copy_options::overwrite_existing);
                std::ofstream("config/vision_pilot.conf", std::ios::app) << "\n" << extra << "\n";
            };
            const auto rejects = [&](const std::string& extra, const char* why) {
                write(extra);
                bool bad = false;
                try { load_vision_pilot_config(); } catch (const std::exception&) { bad = true; }
                if (!bad) throw std::runtime_error(why);
            };
            write("fusion.window_collapse_ratio = 0.45\nfusion.collapse_candidate_stable_s = 2.5\n"
                  "fusion.retain_min_span_m = 9.0\ntruck_safety.path_retain_s = 10.0\n"
                  "truck_safety.path_retain_distance_m = 15.0\ntruck_safety.path_retain_speed_mps = 0.7\n");
            const auto enabled = load_vision_pilot_config();
            if (enabled.inference.window_collapse_ratio != 0.45f
                || enabled.inference.collapse_candidate_stable_s != 2.5f
                || enabled.inference.retain_min_span_m != 9.0f
                || enabled.truck_safety.path_retain_s != 10.0
                || enabled.truck_safety.path_retain_distance_m != 15.0
                || enabled.truck_safety.path_retain_speed_mps != 0.7)
                throw std::runtime_error("Path retention settings were not loaded");
            rejects("fusion.window_collapse_ratio = 0.45\ntruck_safety.path_retain_s = 3.0\n",
                    "Guard accepted without enough safety retention to outlast it");
            rejects("fusion.window_collapse_ratio = 0.45\n",
                    "Guard accepted with retention disabled");
            rejects("fusion.window_collapse_ratio = 0.95\ntruck_safety.path_retain_s = 10.0\n",
                    "Out-of-range collapse ratio accepted");
            rejects("fusion.window_collapse_ratio = 0.45\ntruck_safety.path_retain_s = 10.0\n"
                    "fusion.retain_min_span_m = 2.0\n", "Out-of-range minimum span accepted");
            rejects("fusion.window_collapse_ratio = 0.45\ntruck_safety.path_retain_s = 10.0\n"
                    "fusion.collapse_candidate_stable_s = 0.3\n",
                    "Collapse confirmation shorter than the ordinary one accepted");
            rejects("truck_safety.path_retain_s = 1.0\n", "Retention shorter than the path-loss grace accepted");
            // Disabled guard must not impose new startup constraints.
            write("fusion.collapse_candidate_stable_s = 0.3\n");
            load_vision_pilot_config();
            write("");
        }
        if (config.truck_safety.brake_capability_mps2 != 0.0 || config.planner_free_road_accel_mps2 != 0.0
            || config.planner_curve_lat_accel_mps2 != 0.0 || config.truck_safety.limited_decel_mps2 != 0.0)
            throw std::runtime_error("New brake capability / planner scale must default to legacy behaviour");
        {
            const auto write = [&](const std::string& extra) {
                std::filesystem::copy_file(argv[1], "config/vision_pilot.conf",
                                           std::filesystem::copy_options::overwrite_existing);
                std::ofstream("config/vision_pilot.conf", std::ios::app) << "\n" << extra << "\n";
            };
            write("truck_safety.limited_decel_mps2 = 0.8\n");
            if (load_vision_pilot_config().truck_safety.limited_decel_mps2 != 0.8)
                throw std::runtime_error("limited_decel_mps2 not loaded");
            for (const char* bad : {"truck_safety.limited_decel_mps2 = -1", "truck_safety.limited_decel_mps2 = 3"}) {
                write(bad);
                bool rejected_decel = false;
                try { load_vision_pilot_config(); } catch (const std::exception&) { rejected_decel = true; }
                if (!rejected_decel) throw std::runtime_error(std::string("Accepted invalid ") + bad);
            }
            write("truck_safety.brake_capability_mps2 = 6.0\nplanner.free_road_accel_mps2 = 4.5\n");
            const auto loaded = load_vision_pilot_config();
            if (loaded.truck_safety.brake_capability_mps2 != 6.0 || loaded.planner_free_road_accel_mps2 != 4.5)
                throw std::runtime_error("Brake capability / planner scale not loaded");
            write("planner.curve_lat_accel_mps2 = 1.962\nplanner.curve_preview_min_m = 8.0\nplanner.curve_preview_max_m = 30.0\n"
                  "planner.curve_decel_mps2 = 2.5\nplanner.curve_min_speed_mps = 4.0\nplanner.curve_lag_s = 0.5\n");
            const auto cv = load_vision_pilot_config();
            if (cv.planner_curve_lat_accel_mps2 != 1.962 || cv.planner_curve_min_m != 8.0 || cv.planner_curve_max_m != 30.0
                || cv.planner_curve_decel_mps2 != 2.5 || cv.planner_curve_min_speed_mps != 4.0 || cv.planner_curve_lag_s != 0.5)
                throw std::runtime_error("Curve preview settings not loaded");
            for (const char* bad : {"planner.curve_lat_accel_mps2 = -1", "planner.curve_lat_accel_mps2 = 9",
                                    "planner.curve_preview_min_m = 40\nplanner.curve_preview_max_m = 30",
                                    "planner.curve_decel_mps2 = 0", "planner.curve_min_speed_mps = 0.1", "planner.curve_lag_s = 9"}) {
                write(bad);
                bool rejected_curve = false;
                try { load_vision_pilot_config(); } catch (const std::exception&) { rejected_curve = true; }
                if (!rejected_curve) throw std::runtime_error(std::string("Accepted invalid curve setting: ") + bad);
            }
            for (const char* bad : {"planner.free_road_accel_mps2 = 20.0", "planner.free_road_accel_mps2 = -1.0",
                                    "truck_safety.brake_capability_mps2 = -2.0"}) {
                write(bad);
                bool rejected_value = false;
                try { load_vision_pilot_config(); } catch (const std::exception&) { rejected_value = true; }
                if (!rejected_value) throw std::runtime_error(std::string("Accepted invalid value: ") + bad);
            }
            std::filesystem::copy_file(argv[1], "config/vision_pilot.conf",
                                       std::filesystem::copy_options::overwrite_existing);
        }
        std::ofstream("config/vision_pilot.conf", std::ios::app)
            << "\ntruck_safety.resume_cte_m = 5.0\n";
        bool rejected = false;
        try { load_vision_pilot_config(); } catch (const std::exception&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Invalid thresholds accepted");
        std::ofstream("config/vision_pilot.conf")
            << "source.mode=ros2\nspeed_limit=3\nL=5.8\ntruck_safety.cte_threshold_m=0.8\n";
        rejected = false;
        try { load_vision_pilot_config(); } catch (const std::exception&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Legacy configuration silently disabled protection");
        std::cout << "Truck config loading, validation and legacy rejection passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; result = 1;
    }
    std::filesystem::current_path(previous);
    std::filesystem::remove_all(temporary);
    return result;
}

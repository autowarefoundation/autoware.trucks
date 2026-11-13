#pragma once

#include <string>
#include <engine/onnx_engine.hpp>
#include <models/inference.hpp>
#include <planning/truck_safety.hpp>

namespace vpe = visionpilot::engine;
namespace vpm = visionpilot::models;

enum class SourceMode { Ros2 = 0, V4l2 = 1, Video = 2 };

struct SourceConfig {
    SourceMode  mode         = SourceMode::Video;
    std::string input_video;
    std::string input_vehicle_speed;
    std::string dataset;
    bool        video_realtime = true;
    bool        video_loop     = false;
    std::string input_camera_topic   = "/camera/image";
    std::string v4l2_device  = "/dev/video0";
    int         v4l2_fps     = 10;
};

// struct PipelineConfig {
//     bool initial_inference_check = true;
// };

struct Config {
    vpe::Config engine;
    vpm::Config inference;
    SourceConfig      source;
    // PipelineConfig    pipeline;
    // Print per-frame fusion debug logs
    bool              fusion_debug   = false;
    // Directory with wheel_white.png / wheel_green.png for steering HUD
    std::string       wheel_dir;

    std::string vehicle_speed_topic;
    std::string vehicle_steering_topic;
    std::string vehicle_acceleration_topic;

    double speed_limit;
    double L;
    // IDM free-road acceleration scale [m/s^2]; <= 0 keeps the planner default.
    double planner_free_road_accel_mps2 = 0.0;
    // Look-ahead curve speed limit (0 lateral acceleration = off).
    double planner_curve_lat_accel_mps2 = 0.0, planner_curve_min_m = 10.0, planner_curve_max_m = 35.0;
    double planner_curve_decel_mps2 = 2.0, planner_curve_min_speed_mps = 3.0, planner_curve_lag_s = 0.6;
    // Pure-pursuit assist: advance the pose by predict_s and subtract damping*(yaw_rate - v*path_curvature). 0 = off.
    double planner_steer_predict_s = 0.0, planner_steer_yaw_damping = 0.0;
    // Curve cap extras (0 / false = off): overspeed response gain [1/s] and the driven-curvature cap.
    double planner_curve_overspeed_gain = 0.0;
    bool planner_curve_current_curvature = false;

    TruckSafetyConfig truck_safety;

    bool visualization_on = false;
    bool webrtc_on = false;
    int webrtc_port;

    // Rerun logging: when enabled, per-frame data is streamed directly to an
    // .rrd recording ready to open in Rerun viewer.
    bool        rrd_on  = false;
    std::string rrd_log = "visionpilot.rrd";
};

static std::string find_config(const std::string& filename) {
    const std::string local  = "config/" + filename;
    const std::string system = "/usr/share/visionpilot/config/" + filename;

    if (std::filesystem::exists(local))  return local;
    if (std::filesystem::exists(system)) return system;

    throw std::runtime_error("Config file not found: " + filename);
}

// Load from key=value .conf file. Expands ~ to $HOME.
// Throws std::runtime_error on missing or invalid config.
Config load_vision_pilot_config();

// Resolve config path from --config <path>, VISIONPILOT_CONFIG env var,
// or default candidates. Returns empty string if nothing found.
std::string resolve_vision_pilot_config_path(int argc, char** argv);

SourceMode parse_source_mode(const std::string& value);

// Short label for debug overlay (video / device path / ROS topic).
std::string source_label(const SourceConfig& source);

#include <config/vision_pilot_config.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

std::string trim(const std::string& s)
{
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

std::string expand_home(std::string p)
{
    if (!p.empty() && p[0] == '~') {
        const char* home = std::getenv("HOME");
        if (!home) throw std::runtime_error("HOME not set, cannot expand ~");
        if (p.size() == 1 || p[1] == '/') p.replace(0, 1, home);
        else throw std::runtime_error("Only ~ and ~/path are supported");
    }
    return p;
}

std::map<std::string, std::string> parse_conf(const std::string& path)
{
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open config: " + path);

    std::map<std::string, std::string> kv;
    std::string line;
    int ln = 0;
    while (std::getline(f, line)) {
        ++ln;
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos)
            throw std::runtime_error(path + ":" + std::to_string(ln) + ": expected key=value");
        std::string key = trim(line.substr(0, eq));
        std::string val = trim(line.substr(eq + 1));
        if (key.empty())
            throw std::runtime_error(path + ":" + std::to_string(ln) + ": empty key");
        kv[key] = val;
    }
    return kv;
}

const std::string& require(const std::map<std::string, std::string>& kv, const std::string& k)
{
    const auto it = kv.find(k);
    if (it == kv.end() || it->second.empty())
        throw std::runtime_error("Missing required config key: " + k);
    return it->second;
}

std::string optional(const std::map<std::string, std::string>& kv,
                     const std::string& k, const std::string& def)
{
    const auto it = kv.find(k);
    return (it == kv.end() || it->second.empty()) ? def : it->second;
}

int parse_int(const std::string& s, const std::string& k)
{
    try { return std::stoi(s); }
    catch (...) { throw std::runtime_error("Invalid int for " + k + ": " + s); }
}

double parse_double(const std::string& s, const std::string& k)
{
    try { return std::stod(s); }
    catch (...) { throw std::runtime_error("Invalid number for " + k + ": " + s); }
}

bool parse_bool(const std::string& s, const std::string& k)
{
    if (s=="1"||s=="true"||s=="True"||s=="yes"||s=="on")  return true;
    if (s=="0"||s=="false"||s=="False"||s=="no"||s=="off") return false;
    throw std::runtime_error("Invalid bool for " + k + ": " + s);
}

bool file_ok(const std::string& p) { return !p.empty() && std::filesystem::is_regular_file(p); }

}  // namespace

SourceMode parse_source_mode(const std::string& v)
{
    if (v=="0"||v=="ros2")  return SourceMode::Ros2;
    if (v=="1"||v=="v4l2")  return SourceMode::V4l2;
    if (v=="2"||v=="video") return SourceMode::Video;
    throw std::runtime_error("Invalid source.mode: '" + v + "'. Use video|ros2|v4l2 (or 0/1/2)");
}

std::string source_label(const SourceConfig& source)
{
    switch (source.mode) {
    case SourceMode::Video: return "video";
    case SourceMode::V4l2:  return source.v4l2_device;
    case SourceMode::Ros2:  return source.input_camera_topic;
    }
    return {};
}

Config load_vision_pilot_config()
{
    // Load default config
    auto kv = parse_conf(find_config("vision_pilot.conf"));
    Config cfg;

    cfg.engine.provider     = optional(kv, "engine.provider",     "cpu");
    cfg.engine.precision    = optional(kv, "model.precision",    "fp32");
    cfg.engine.device_id    = parse_int(optional(kv, "engine.device_id", "0"), "engine.device_id");
    cfg.engine.cache_dir    = expand_home(optional(kv, "engine.cache_dir", "/tmp/visionpilot_trt_cache"));
    cfg.engine.workspace_gb = parse_double(optional(kv, "engine.workspace_gb", "1.0"), "engine.workspace_gb");
    cfg.engine.cpu_intra_op_threads = parse_int(optional(kv, "engine.cpu_intra_op_threads", "8"),
        "engine.cpu_intra_op_threads");
    if (cfg.engine.cpu_intra_op_threads < 1 || cfg.engine.cpu_intra_op_threads > 64)
        throw std::runtime_error("engine.cpu_intra_op_threads must be between 1 and 64");

    cfg.inference.precision    = optional(kv, "model.precision",    "fp32");
    cfg.inference.fusion_debug = parse_bool(optional(kv, "fusion.debug", "false"), "fusion.debug");
    cfg.inference.cte_bias_m   = static_cast<float>(
        parse_double(optional(kv, "fusion.cte_bias_m", "0.0"), "fusion.cte_bias_m"));
    cfg.inference.reference_x_m = static_cast<float>(
        parse_double(optional(kv, "fusion.reference_x_m", "-1.0"), "fusion.reference_x_m"));

    cfg.source.mode          = parse_source_mode(optional(kv, "source.mode", "video"));

    cfg.source.v4l2_device   = optional(kv, "source.v4l2_device", "/dev/video0");
    cfg.source.v4l2_fps      = parse_int(optional(kv, "source.v4l2_fps", "10"), "source.v4l2_fps");
    // cfg.pipeline.initial_inference_check = parse_bool(
    //     optional(kv, "pipeline.initial_inference_check", "true"),
    //     "pipeline.initial_inference_check");

    cfg.fusion_debug = parse_bool(optional(kv, "fusion.debug", "false"), "fusion.debug");

    cfg.speed_limit = parse_double(optional(kv, "speed_limit", ""), "speed_limit");
    cfg.L = parse_double(optional(kv, "L", ""), "L");
    cfg.planner_free_road_accel_mps2 = parse_double(
        optional(kv, "planner.free_road_accel_mps2", "0.0"), "planner.free_road_accel_mps2");
    if (!(cfg.planner_free_road_accel_mps2 >= 0.0 && cfg.planner_free_road_accel_mps2 <= 15.0))
        throw std::runtime_error("planner.free_road_accel_mps2 must be within [0, 15]");
    cfg.planner_curve_lat_accel_mps2 = parse_double(optional(kv, "planner.curve_lat_accel_mps2", "0.0"), "planner.curve_lat_accel_mps2");
    cfg.planner_curve_min_m = parse_double(optional(kv, "planner.curve_preview_min_m", "10.0"), "planner.curve_preview_min_m");
    cfg.planner_curve_max_m = parse_double(optional(kv, "planner.curve_preview_max_m", "35.0"), "planner.curve_preview_max_m");
    cfg.planner_curve_decel_mps2 = parse_double(optional(kv, "planner.curve_decel_mps2", "2.0"), "planner.curve_decel_mps2");
    cfg.planner_curve_min_speed_mps = parse_double(optional(kv, "planner.curve_min_speed_mps", "3.0"), "planner.curve_min_speed_mps");
    cfg.planner_curve_lag_s = parse_double(optional(kv, "planner.curve_lag_s", "0.6"), "planner.curve_lag_s");
    if (!(cfg.planner_curve_lat_accel_mps2 >= 0.0 && cfg.planner_curve_lat_accel_mps2 <= 6.0)
        || !(cfg.planner_curve_min_m >= 0.0 && cfg.planner_curve_min_m < cfg.planner_curve_max_m && cfg.planner_curve_max_m <= 60.0)
        || !(cfg.planner_curve_decel_mps2 > 0.0 && cfg.planner_curve_decel_mps2 <= 8.0)
        || !(cfg.planner_curve_min_speed_mps >= 0.5 && cfg.planner_curve_min_speed_mps <= 10.0)
        || !(cfg.planner_curve_lag_s >= 0.0 && cfg.planner_curve_lag_s <= 3.0))
        throw std::runtime_error("Invalid planner.curve_* settings");
    cfg.planner_curve_overspeed_gain = parse_double(
        optional(kv, "planner.curve_overspeed_gain", "0.0"), "planner.curve_overspeed_gain");
    cfg.planner_curve_current_curvature = parse_bool(
        optional(kv, "planner.curve_current_curvature", "false"), "planner.curve_current_curvature");
    if (!(cfg.planner_curve_overspeed_gain >= 0.0 && cfg.planner_curve_overspeed_gain <= 5.0))
        throw std::runtime_error("planner.curve_overspeed_gain must be within [0, 5]");
    cfg.planner_steer_predict_s = parse_double(optional(kv, "planner.steer_predict_s", "0.0"), "planner.steer_predict_s");
    cfg.planner_steer_yaw_damping = parse_double(optional(kv, "planner.steer_yaw_damping", "0.0"), "planner.steer_yaw_damping");
    if (!(cfg.planner_steer_predict_s >= 0.0 && cfg.planner_steer_predict_s <= 1.5)
        || !(cfg.planner_steer_yaw_damping >= 0.0 && cfg.planner_steer_yaw_damping <= 1.0))
        throw std::runtime_error("Invalid planner.steer_* settings (predict_s in [0,1.5], yaw_damping in [0,1])");
    if (kv.count("truck_safety.cte_threshold_m") || kv.count("truck_safety.epsi_threshold_rad"))
        throw std::runtime_error("Legacy truck safety config: use config/vision_pilot_carla_truck.conf");
    cfg.truck_safety.enabled = parse_bool(
        optional(kv, "truck_safety.enabled", "false"), "truck_safety.enabled");
    cfg.inference.robust_path = parse_bool(optional(kv, "fusion.robust_path",
        cfg.truck_safety.enabled ? "true" : "false"), "fusion.robust_path");
    cfg.inference.path_memory_s = parse_double(optional(kv, "fusion.path_memory_s", "15.0"), "fusion.path_memory_s");
    cfg.inference.max_observed_range_m = parse_double(optional(kv, "fusion.max_observed_range_m", "45.0"), "fusion.max_observed_range_m");
    cfg.inference.near_line_span_m = parse_double(optional(kv, "fusion.near_line_span_m", "12.0"), "fusion.near_line_span_m");
    cfg.inference.temporal_jump_threshold_m = parse_double(
        optional(kv, "fusion.temporal_jump_threshold_m", "0.80"), "fusion.temporal_jump_threshold_m");
    cfg.inference.temporal_candidate_delta_m = parse_double(
        optional(kv, "fusion.temporal_candidate_delta_m", "0.25"), "fusion.temporal_candidate_delta_m");
    cfg.inference.temporal_candidate_stable_s = parse_double(
        optional(kv, "fusion.temporal_candidate_stable_s", "0.55"), "fusion.temporal_candidate_stable_s");
    cfg.inference.window_collapse_ratio = parse_double(
        optional(kv, "fusion.window_collapse_ratio", "0.0"), "fusion.window_collapse_ratio");
    cfg.inference.collapse_candidate_stable_s = parse_double(
        optional(kv, "fusion.collapse_candidate_stable_s", "3.0"), "fusion.collapse_candidate_stable_s");
    cfg.inference.retain_min_span_m = parse_double(
        optional(kv, "fusion.retain_min_span_m", "8.0"), "fusion.retain_min_span_m");
    if (cfg.inference.window_collapse_ratio < 0 || cfg.inference.window_collapse_ratio > 0.9
        || cfg.inference.collapse_candidate_stable_s > 10
        || cfg.inference.retain_min_span_m < 4 || cfg.inference.retain_min_span_m > 30)
        throw std::runtime_error("Invalid window-collapse guard settings");
    if (cfg.inference.window_collapse_ratio > 0
        && cfg.inference.collapse_candidate_stable_s < cfg.inference.temporal_candidate_stable_s)
        throw std::runtime_error("collapse_candidate_stable_s must not be shorter than temporal_candidate_stable_s");
    if (cfg.inference.path_memory_s < 1 || cfg.inference.path_memory_s > 30
        || cfg.inference.max_observed_range_m < 15 || cfg.inference.max_observed_range_m > 80
        || cfg.inference.near_line_span_m < 5 || cfg.inference.near_line_span_m > 25
        || cfg.inference.temporal_jump_threshold_m < .5 || cfg.inference.temporal_jump_threshold_m > 2.0
        || cfg.inference.temporal_candidate_delta_m < .1 || cfg.inference.temporal_candidate_delta_m > 1.0
        || cfg.inference.temporal_candidate_stable_s < .2 || cfg.inference.temporal_candidate_stable_s > 2.0)
        throw std::runtime_error("Invalid reference path memory/range/span");
    cfg.truck_safety.warn_cte_m = parse_double(
        optional(kv, "truck_safety.warn_cte_m", "0.80"), "truck_safety.warn_cte_m");
    cfg.truck_safety.warn_epsi_rad = parse_double(
        optional(kv, "truck_safety.warn_epsi_rad", "0.20"), "truck_safety.warn_epsi_rad");
    cfg.truck_safety.stop_cte_m = parse_double(
        optional(kv, "truck_safety.stop_cte_m", "1.40"), "truck_safety.stop_cte_m");
    cfg.truck_safety.stop_epsi_rad = parse_double(
        optional(kv, "truck_safety.stop_epsi_rad", "0.35"), "truck_safety.stop_epsi_rad");
    cfg.truck_safety.resume_cte_m = parse_double(
        optional(kv, "truck_safety.resume_cte_m", "0.45"), "truck_safety.resume_cte_m");
    cfg.truck_safety.resume_epsi_rad = parse_double(
        optional(kv, "truck_safety.resume_epsi_rad", "0.10"), "truck_safety.resume_epsi_rad");
    cfg.truck_safety.recovery_cte_m = parse_double(
        optional(kv, "truck_safety.recovery_cte_m", "2.80"), "truck_safety.recovery_cte_m");
    cfg.truck_safety.recovery_epsi_rad = parse_double(
        optional(kv, "truck_safety.recovery_epsi_rad", "0.50"), "truck_safety.recovery_epsi_rad");
    cfg.truck_safety.limited_speed_mps = parse_double(
        optional(kv, "truck_safety.limited_speed_mps", "1.0"), "truck_safety.limited_speed_mps");
    cfg.truck_safety.recovery_speed_mps = parse_double(
        optional(kv, "truck_safety.recovery_speed_mps", "0.40"), "truck_safety.recovery_speed_mps");
    cfg.truck_safety.recovery_large_error_speed_mps = parse_double(
        optional(kv, "truck_safety.recovery_large_error_speed_mps", "0.25"),
        "truck_safety.recovery_large_error_speed_mps");
    cfg.truck_safety.path_loss_grace_s = parse_double(
        optional(kv, "truck_safety.path_loss_grace_s", "0.80"), "truck_safety.path_loss_grace_s");
    cfg.truck_safety.path_hold_decel_mps2 = parse_double(
        optional(kv, "truck_safety.path_hold_decel_mps2", "0.50"), "truck_safety.path_hold_decel_mps2");
    cfg.truck_safety.path_retain_s = parse_double(
        optional(kv, "truck_safety.path_retain_s", "0.0"), "truck_safety.path_retain_s");
    cfg.truck_safety.path_retain_distance_m = parse_double(
        optional(kv, "truck_safety.path_retain_distance_m", "12.0"), "truck_safety.path_retain_distance_m");
    cfg.truck_safety.path_retain_speed_mps = parse_double(
        optional(kv, "truck_safety.path_retain_speed_mps", "0.80"), "truck_safety.path_retain_speed_mps");
    cfg.truck_safety.recovery_path_grace_s = parse_double(
        optional(kv, "truck_safety.recovery_path_grace_s", "0.80"), "truck_safety.recovery_path_grace_s");
    cfg.truck_safety.brake_mps2 = parse_double(
        optional(kv, "truck_safety.brake_mps2", "2.0"), "truck_safety.brake_mps2");
    cfg.truck_safety.limited_decel_mps2 = parse_double(
        optional(kv, "truck_safety.limited_decel_mps2", "0.0"), "truck_safety.limited_decel_mps2");
    cfg.truck_safety.limited_warn_speed_mps = parse_double(
        optional(kv, "truck_safety.limited_warn_speed_mps", "0.0"), "truck_safety.limited_warn_speed_mps");
    cfg.truck_safety.limited_stop_speed_mps = parse_double(
        optional(kv, "truck_safety.limited_stop_speed_mps", "0.0"), "truck_safety.limited_stop_speed_mps");
    cfg.truck_safety.nearfield_speed_mps = parse_double(
        optional(kv, "truck_safety.nearfield_speed_mps", "0.0"), "truck_safety.nearfield_speed_mps");
    cfg.truck_safety.brake_capability_mps2 = parse_double(
        optional(kv, "truck_safety.brake_capability_mps2", "0.0"), "truck_safety.brake_capability_mps2");
    cfg.truck_safety.recovery_accel_mps2 = parse_double(
        optional(kv, "truck_safety.recovery_accel_mps2", "0.30"), "truck_safety.recovery_accel_mps2");
    cfg.truck_safety.steering_limit_rad = parse_double(
        optional(kv, "truck_safety.steering_limit_rad", "0.18"), "truck_safety.steering_limit_rad");
    cfg.truck_safety.stable_s = parse_double(
        optional(kv, "truck_safety.stable_s", "1.0"), "truck_safety.stable_s");
    cfg.truck_safety.stop_hold_s = parse_double(
        optional(kv, "truck_safety.stop_hold_s", "1.0"), "truck_safety.stop_hold_s");
    cfg.truck_safety.presteer_s = parse_double(
        optional(kv, "truck_safety.presteer_s", "1.2"), "truck_safety.presteer_s");
    cfg.truck_safety.collision_cooldown_s = parse_double(
        optional(kv, "truck_safety.collision_cooldown_s", "2.0"), "truck_safety.collision_cooldown_s");
    cfg.truck_safety.telemetry_timeout_s = parse_double(
        optional(kv, "truck_safety.telemetry_timeout_s", "1.0"), "truck_safety.telemetry_timeout_s");
    cfg.truck_safety.front_margin_m = parse_double(
        optional(kv, "truck_safety.front_margin_m", "1.0"), "truck_safety.front_margin_m");
    cfg.truck_safety.reaction_s = parse_double(
        optional(kv, "truck_safety.reaction_s", "0.6"), "truck_safety.reaction_s");
    cfg.truck_safety.approach_buffer_s = parse_double(
        optional(kv, "truck_safety.approach_buffer_s", "2.0"), "truck_safety.approach_buffer_s");
    cfg.truck_safety.cipo_confirm_s = parse_double(
        optional(kv, "truck_safety.cipo_confirm_s", "0.30"), "truck_safety.cipo_confirm_s");
    cfg.truck_safety.restart_clearance_m = parse_double(
        optional(kv, "truck_safety.restart_clearance_m", "3.0"), "truck_safety.restart_clearance_m");
    cfg.truck_safety.progress_timeout_s = parse_double(
        optional(kv, "truck_safety.progress_timeout_s", "8.0"), "truck_safety.progress_timeout_s");
    cfg.truck_safety.recovery_total_timeout_s = parse_double(
        optional(kv, "truck_safety.recovery_total_timeout_s", "120.0"), "truck_safety.recovery_total_timeout_s");
    cfg.truck_safety.recovery_total_distance_m = parse_double(
        optional(kv, "truck_safety.recovery_total_distance_m", "20.0"), "truck_safety.recovery_total_distance_m");
    // The collapse guard delays adoption of a collapsed candidate; the safety
    // retention has to outlast that delay plus the confirmation of the adopted
    // fit, otherwise the truck stops before the guard can resolve anything.
    if (cfg.inference.window_collapse_ratio > 0
        && cfg.truck_safety.path_retain_s < cfg.inference.collapse_candidate_stable_s
                                            + cfg.truck_safety.stable_s + 1.0)
        throw std::runtime_error(
            "fusion.window_collapse_ratio requires truck_safety.path_retain_s >= "
            "fusion.collapse_candidate_stable_s + truck_safety.stable_s + 1.0");
    if (cfg.truck_safety.enabled) cfg.truck_safety.validate();

    cfg.visualization_on = parse_bool(optional(kv, "visualization_on", "false"), "visualization_on");
    cfg.webrtc_on = parse_bool(optional(kv, "webrtc_on", "false"), "webrtc_on");
    cfg.webrtc_port =  parse_int(optional(kv, "webrtc_port", "8080"), "webrtc_port");

    cfg.rrd_on  = parse_bool(optional(kv, "rrd_on", "false"), "rrd_on");
    cfg.rrd_log = optional(kv, "rrd_log", "visionpilot.rrd");

    { const std::string raw = optional(kv, "debug.wheel_dir", "");
      cfg.wheel_dir = raw.empty() ? "" : expand_home(raw); }

    // Load ROS2 config config
#ifdef ENABLE_ROS2_INTERFACE
    kv = parse_conf(find_config("vision_pilot_ros2.conf"));
    cfg.source.input_camera_topic = optional(kv, "source.input_camera_topic",  "/camera/image");
    cfg.vehicle_speed_topic = optional(kv, "vehicle_speed_topic", "/vehicle/speed");
    cfg.vehicle_steering_topic = optional(kv, "vehicle_steering_topic", "/vehicle/steering_cmd");
    cfg.vehicle_acceleration_topic = optional(kv, "vehicle_acceleration_topic", "/vehicle/throttle_cmd");
#endif

    // Load test configuration
    if (cfg.source.mode == SourceMode::Video) {
        kv = parse_conf(find_config("vision_pilot_test.conf"));

        // Load input video config
        cfg.source.input_video = optional(kv, "source.input_video", "");
        if (cfg.source.input_video.empty())
            throw std::runtime_error("source.mode=video requires source.input_video");
        if (!file_ok(cfg.source.input_video))
            throw std::runtime_error("source.video_path not found: " + cfg.source.input_video);
        // Load input vehicle speed config
        cfg.source.input_vehicle_speed = optional(kv, "source.input_vehicle_speed", "");
        if (cfg.source.input_vehicle_speed.empty())
            throw std::runtime_error("source.mode=video requires source.input_vehicle_speed");
        if (!file_ok(cfg.source.input_vehicle_speed))
            throw std::runtime_error("source.video_path not found: " + cfg.source.input_vehicle_speed);
        // Load dataset config
        cfg.source.dataset = optional(kv, "source.dataset", "");
        if (cfg.source.dataset.empty())
            throw std::runtime_error("source.mode=video requires source.dataset");

        cfg.source.video_realtime= parse_bool(optional(kv, "source.video_realtime", "true"), "source.video_realtime");
        cfg.source.video_loop    = parse_bool(optional(kv, "source.video_loop",     "false"), "source.video_loop");
    }

    return cfg;
}

std::string resolve_vision_pilot_config_path(int argc, char** argv)
{
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--config" || a == "-c") return argv[i + 1];
        const std::string pfx = "--config=";
        if (a.rfind(pfx, 0) == 0) return a.substr(pfx.size());
    }
    if (const char* e = std::getenv("VISIONPILOT_CONFIG"); e && file_ok(e)) return e;
    for (const char* c : {"config/vision_pilot.conf", "vision_pilot.conf"})
        if (file_ok(c)) return c;
    return {};
}

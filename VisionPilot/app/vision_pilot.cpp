// VisionPilot — preprocess → inference → fusion → display
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>

#include <config/vision_pilot_config.hpp>
#include <common/utils.hpp>
#include <engine/onnx_engine.hpp>
#include <vehicle_interface/vehicle_interface.hpp>
#include <vehicle_interface/can_interface.hpp>
#include <image_preprocessing/image_preprocessor.hpp>
#include <logging/logger.hpp>
#include <models/inference.hpp>
#include <planning/planning.hpp>
#include <visualization/visualization.hpp>
#include <debug/debug_draw.hpp>

#include "camera_interface/v4l2_camera_interface.hpp"
#include "camera_interface/file_interface.hpp"
#include "vehicle_interface/file_interface.hpp"

#if ENABLE_ROS2_INTERFACE
#include <rclcpp/rclcpp.hpp>
#include <camera_ros2_interface/camera_ros2_interface.hpp>
#include <vehicle_ros2_interface/vehicle_ros2_interface.hpp>
#endif

namespace ve = visionpilot::engine;
namespace vm = visionpilot::models;
namespace vd = visionpilot::debug;

int main(int argc, char** argv)
{
    Config cfg;
    try { cfg = load_vision_pilot_config(); }
    catch (const std::exception& e)
    {
        VP_ERROR("Config: %s", e.what());
        return 1;
    }

    // ── CLI flags ─────────────────────────────────────────────────────────────
    bool show_window = true;
    bool debug_viz = false;
    bool pip_window = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg(argv[i]);
        if (arg == "--debug-viz") debug_viz = true;
        else if (arg == "--no-window") show_window = false;
        else if (arg == "--pip-window") {
            pip_window = true;
        }
    }
    // PiP is explicitly interactive, so it wins if callers also retained the
    // headless flag from the normal container command.
    if (pip_window) show_window = true;

    std::shared_ptr<CameraInterface> camera_interface;
    std::shared_ptr<VehicleInterface> vehicle_interface;
#if ENABLE_ROS2_INTERFACE
    rclcpp::init(argc, argv);
    camera_interface = std::make_unique<CameraRos2Interface>(cfg.source.input_camera_topic);
    vehicle_interface = std::make_shared<VehicleRos2Interface>(cfg.vehicle_speed_topic,
                                                               cfg.vehicle_steering_topic,
                                                               cfg.vehicle_acceleration_topic);
#else
    if (cfg.source.mode == SourceMode::Video)
    {
        camera_interface = std::make_unique<camera_interface::FileInterface>(
            cfg.source.input_video, cfg.source.video_loop, cfg.source.video_realtime);
        vehicle_interface = std::make_shared<FileInterface>(cfg.source.input_vehicle_speed);
    }
    else
    {
        camera_interface = std::make_unique<camera_interface::V4L2CameraInterface>(
            cfg.source.v4l2_device, static_cast<uint32_t>(cfg.source.v4l2_fps));
        vehicle_interface = std::make_shared<CanInterface>();
    }
#endif

    if (cfg.engine.provider == "cpu") cv::setNumThreads(1);
    ImagePreprocessor preprocessor;
    ve::OnnxEngine engine(cfg.engine);
    vm::InferencePipeline pipeline(engine, cfg.inference);
    if (cfg.truck_safety.enabled && cfg.inference.robust_path)
        pipeline.set_pose_provider([vehicle_interface](double stamp) {
            return vehicle_interface->vehicle_state(stamp).pose;
        });
    Planner planner(cfg.speed_limit, cfg.L, cfg.planner_free_road_accel_mps2);
    planner.set_curve_preview({cfg.planner_curve_lat_accel_mps2, cfg.planner_curve_min_m, cfg.planner_curve_max_m,
                               cfg.planner_curve_decel_mps2, cfg.planner_curve_min_speed_mps, cfg.planner_curve_lag_s,
                               cfg.planner_curve_overspeed_gain, cfg.planner_curve_current_curvature});
    planner.set_steer_assist({cfg.planner_steer_predict_s, cfg.planner_steer_yaw_damping});
    TruckSafety truck_safety(cfg.truck_safety);
    auto last_safety_mode = TruckSafety::Mode::Stopped;
    std::string last_safety_reason;
    double last_safety_log = -1.0, last_collision_age = -1.0, path_lost_since = -1.0;
    double last_path_log = -1.0;
    bool path_tracking_reset = false;
    if (cfg.rrd_on) logging::Rerun::init(cfg.rrd_log);

    // ── Init visualization assets once based on mode ──────────────────────────
    if (debug_viz)
    {
        VP_INFO("[Viz] Debug mode — annotated telemetry overlay");
        vd::init_wheel_assets(cfg.wheel_dir);
        vd::init_homography();
    }
    else
    {
        VP_INFO("[Viz] Production mode — clean HUD");
        visualization::init_production_assets();
    }

    // ── Initialize camera interface ───────────────────────────────────────────

    if (!camera_interface || !camera_interface->is_device_open())
    {
        VP_ERROR("Cannot open frame source");
        return 1;
    }

    // ── Initialize display ────────────────────────────────────────────────────
    visualization::Visualization visualization({
        cfg.webrtc_on, cfg.webrtc_port, show_window, pip_window,
    });
    const bool visualization_enabled = cfg.visualization_on || pip_window;

    const cv::Size net_size(vm::AutoDrive::NET_W, vm::AutoDrive::NET_H);
    cv::Mat frame, warped, resized;
    bool h_resized_set = false;
    cv::Mat H = load_matrix("H.yaml", "H");
    while (true)
    {
        auto [ok, frame] = camera_interface->get_latest_frame();
        if (!ok || frame.empty())
        {
            if (cfg.source.mode == SourceMode::Video && !cfg.source.video_loop) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }

        preprocessor.preprocess(frame, warped, resized, net_size);
        cv::Size frame_size = frame.size();
        // One-time: tell the pipeline how to project AutoSteer/AutoSpeed outputs
        // back to world when those networks run on the plain-resized image.
        if (!h_resized_set)
        {
            pipeline.set_H_resized(H, frame_size);
            h_resized_set = true;
        }

        // ── Default frame no inference ────────────────────────────────────────────
        cv::Mat display_frame = resized;

        const double source_stamp = camera_interface->frame_timestamp_s();
        const auto captured_state = cfg.truck_safety.enabled
            ? vehicle_interface->vehicle_state(source_stamp) : SimulatorVehicleState{};
        if (auto r = pipeline.process(warped, resized, source_stamp, captured_state.pose))
        {
            // pipeline.latency().print();

            const auto current_state = cfg.truck_safety.enabled
                ? vehicle_interface->vehicle_state() : SimulatorVehicleState{};
            const bool reference_tracking = cfg.truck_safety.enabled && cfg.inference.robust_path;
            const double source_age = current_state.pose.valid && source_stamp>=0
                ? current_state.pose.stamp_s-source_stamp : std::numeric_limits<double>::infinity();
            const bool aligned_state = current_state.pose.valid && r->source_pose.valid
                && current_state.age_s <= cfg.truck_safety.telemetry_timeout_s
                && source_stamp >= 0 && source_age >= -.12 && source_age <= 1.2;
            const char* sync_reason = !current_state.pose.valid ? "state_missing"
                : current_state.age_s > cfg.truck_safety.telemetry_timeout_s ? "state_stale"
                : !r->source_pose.valid ? "image_pose_missing"
                : source_stamp < 0 ? "image_stamp_missing"
                : source_age < -.12 ? "image_future"
                : source_age > 1.2 ? "image_expired" : "ok";
            const auto captured_lateral=r->lateral;
            if (reference_tracking && aligned_state)
                visionpilot::fusion::rebase_reference(r->lateral,current_state.pose);
            const double ego_v = reference_tracking && current_state.pose.valid
                ? std::max(0.0,current_state.speed_mps) : vehicle_interface->read();
            // Fusion describes the path in the ego frame (+left). The MPC
            // tracks ego-minus-path errors: +cte = ego left of the path,
            // +epsi = ego heading left of the path tangent.
            const double cte = -r->lateral.cte_m;
            const double epsi = -r->lateral.yaw_rad;
            const double kappa = r->lateral.curvature;

            // has_cipo: tracker-based — true only when filter tracks a target
            // closer than D_MAX. cipo_raw_found alone must not gate the planner.
            static constexpr double D_MAX = 150.0;
            const bool has_cipo = r->cipo.valid && r->cipo.distance_m < D_MAX;
            const double cipo_v = has_cipo ? std::max(0.0,ego_v+r->cipo.velocity_ms) : cfg.speed_limit;
            const double cipo_dist = r->cipo.distance_m;

            const double raw_cte = -static_cast<double>(r->lateral.raw_cte_m);
            const auto telemetry = vehicle_interface->safety_status();
            TruckSafety::Input safety_input;
            safety_input.now_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            if (reference_tracking) {
                // Always stay in the simulation epoch, including the first
                // frames before the state subscriber has been discovered.
                // Image time also advances while motion telemetry is stale.
                safety_input.now_s = std::isfinite(source_stamp) && source_stamp >= 0.0 ? source_stamp : 0.0;
                if (current_state.pose.valid)
                    safety_input.now_s = std::max(safety_input.now_s,current_state.pose.stamp_s);
                if (safety_input.now_s < last_path_log) last_path_log = -1.0;
                if (safety_input.now_s < last_safety_log) last_safety_log = -1.0;
            }
            safety_input.speed_mps = ego_v;
            safety_input.cte_m = cte;
            safety_input.epsi_rad = epsi;
            safety_input.curvature = kappa;
            safety_input.path_valid = r->lateral.path_valid && r->lateral.valid;
            if (reference_tracking && !aligned_state) safety_input.path_valid=false;
            safety_input.path_retained = retained_path_flag(
                reference_tracking, aligned_state, safety_input.path_valid, r->lateral.path_retained);
            safety_input.path_cte_m = -r->lateral.raw_cte_m;
            safety_input.path_epsi_rad = -r->lateral.raw_yaw_rad;
            safety_input.recovery_path_valid = safety_input.path_valid
                && r->lateral.path_inliers >= 12
                && r->lateral.path_inliers >= 0.60 * r->lateral.path_points
                && r->lateral.path_x_max_m - r->lateral.path_x_min_m >= 5.0
                && r->lateral.path_x_min_m <= (reference_tracking ? 25.0 : 12.0);
            safety_input.reference_aligned = !reference_tracking || aligned_state;
            safety_input.telemetry_valid = telemetry.valid && (!reference_tracking || current_state.pose.valid);
            safety_input.telemetry_age_s = reference_tracking
                ? std::max(telemetry.age_s,current_state.age_s) : telemetry.age_s;
            safety_input.clearance_m = telemetry.clearance_m;
            safety_input.pitch_rad = telemetry.pitch_rad;
            safety_input.roll_rad = telemetry.roll_rad;
            safety_input.collision_age_s = telemetry.collision_age_s;
            safety_input.has_cipo = has_cipo;
            safety_input.cipo_distance_m = cipo_dist;
            Plan reference_plan{0.0,{0.0,0.0},{}};
            if (reference_tracking) {
                safety_input.reference_tracking=true;
                safety_input.lane_error_trusted=r->lateral.nearfield_trusted;
                double raw_y,raw_yaw,fused_y,fused_yaw;
                const double check_x=std::max(1.0,static_cast<double>(r->lateral.path_x_min_m)+2.0);
                if (visionpilot::path_at_x(r->lateral.raw_reference,check_x,raw_y,raw_yaw)
                    && visionpilot::path_at_x(r->lateral.reference,check_x,fused_y,fused_yaw)) {
                    safety_input.reference_innovation_m=raw_y-fused_y;
                    safety_input.reference_innovation_yaw_rad=visionpilot::wrap_angle(raw_yaw-fused_yaw);
                } else {
                    safety_input.recovery_path_valid=false;
                }
                reference_plan=planner.compute_path_plan(r->lateral.reference,ego_v,
                    current_state.wheelbase_m,current_state.rear_axle_offset_m,
                    r->lateral.path_x_min_m,r->lateral.nearfield_trusted,
                    has_cipo,cipo_v,cipo_dist,cfg.truck_safety.steering_limit_rad,
                    aligned_state ? r->lateral.reference_pose : visionpilot::Pose2D{},
                    current_state.yaw_rate_radps);
                safety_input.path_steering_valid=aligned_state && r->lateral.valid
                    && current_state.pose.stamp_s-r->lateral.reference_stamp_s
                        <= path_steering_age_limit_s(safety_input.path_retained,
                                                     cfg.truck_safety.path_retain_s);
                safety_input.path_steering_rad=reference_plan.steering.front();
            }

            if (reference_tracking) {
                // Read-only per-frame steering diagnostics (env VP_STEER_TRACE=<path>); never used for control.
                static FILE* steer_trace = [] {
                    const char* path = std::getenv("VP_STEER_TRACE");
                    FILE* f = (path && *path) ? std::fopen(path, "w") : nullptr;
                    if (f) std::fputs("image_stamp,pose_x,pose_y,pose_yaw,speed,cte,epsi,path_valid,path_xmin,path_xmax,"
                                      "target_x,target_y,rear_x,curvature,delta,delta_unclamped,path_yaw_at_target,"
                                      "wheelbase,rear_offset,path_y_5,path_y_10,path_y_15,path_y_20,path_y_30,"
                                      "predict_dyaw,damping,kappa_ref,yaw_rate,"
                                      "ref0_x,ref0_y,ref1_x,ref1_y,ref2_x,ref2_y,epsi_pair\n", f);
                    return f;
                }();
                if (steer_trace) {
                    const auto& tr = planner.last_path_plan_trace();
                    double py[5] = {NAN, NAN, NAN, NAN, NAN}, unused_yaw;
                    const double xs[5] = {5, 10, 15, 20, 30};
                    for (int k = 0; k < 5; ++k)
                        if (!visionpilot::path_at_x(r->lateral.reference, xs[k], py[k], unused_yaw)) py[k] = NAN;
                    std::fprintf(steer_trace, "%.3f,%.3f,%.3f,%.5f,%.3f,%.4f,%.5f,%d,%.2f,%.2f,%.3f,%.4f,%.3f,%.6f,%.5f,%.5f,%.5f,%.3f,%.3f,"
                                 "%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%.5f,%.6f,%.5f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.5f\n",
                                 source_stamp, current_state.pose.x_m, current_state.pose.y_m, current_state.pose.yaw_rad, ego_v,
                                 cte, epsi, tr.valid ? 1 : 0, (double)r->lateral.path_x_min_m, (double)r->lateral.path_x_max_m,
                                 tr.target_x_m, tr.target_y_m, tr.rear_x_m, tr.curvature, tr.delta_rad, tr.clamp_unsaturated_delta_rad,
                                 tr.path_yaw_rad, current_state.wheelbase_m, current_state.rear_axle_offset_m,
                                 py[0], py[1], py[2], py[3], py[4],
                                 tr.predict_dyaw_rad, tr.damping_rad, tr.kappa_ref, tr.yaw_rate_rps,
                                 tr.ref_x0, tr.ref_y0, tr.ref_x1, tr.ref_y1, tr.ref_x2, tr.ref_y2,
                                 -(double)r->lateral.yaw_pair_rad);
                    std::fflush(steer_trace);
                }
            }

            if (cfg.truck_safety.enabled) {
                // Discard pre-impact tracking state before reacquiring a path.
                if (telemetry.valid && telemetry.collision_age_s >= 0.0
                    && (last_collision_age < 0.0
                        || telemetry.collision_age_s + 0.05 < last_collision_age))
                    pipeline.reset_lateral_tracking();
                last_collision_age = telemetry.collision_age_s;
                if (!safety_input.path_valid && !reference_tracking) {
                    if (path_lost_since < 0.0) path_lost_since = safety_input.now_s;
                    if (!path_tracking_reset && safety_input.now_s - path_lost_since
                            >= cfg.truck_safety.path_loss_grace_s + 0.5) {
                        pipeline.reset_lateral_tracking();
                        path_tracking_reset = true;
                    }
                } else {
                    path_lost_since = -1.0;
                    path_tracking_reset = false;
                }
            }

            const auto decision = truck_safety.update(safety_input);
            const bool safety_override = cfg.truck_safety.enabled
                && (decision.mode == TruckSafety::Mode::Stopped
                    || decision.mode == TruckSafety::Mode::Recovering || decision.path_held);
            Plan plan = reference_tracking ? reference_plan
                : safety_override ? Plan{0.0, {0.0, 0.0}, {}}
                : planner.compute_plan(
                    cte, epsi, kappa, ego_v, has_cipo, cipo_v, cipo_dist);
            truck_safety.apply(plan, safety_input, cfg.L);

            if (cfg.truck_safety.enabled
                && (decision.mode != last_safety_mode
                    || std::string(decision.reason) != last_safety_reason
                    || safety_input.now_s - last_safety_log >= 1.0)) {
                VP_INFO("[TruckSafety] state=%s reason=%s path=%s clearance=%.2fm "
                        "speed=%.2fm/s cte=%.2fm epsi=%.3frad cap=%.2fm/s gap=%.2fm cipo=%s "
                        "fit=%s pts=%d inliers=%d recovery_path=%s hold=%s path_age=%.2fs "
                        "recovery_issue=%s recovery_untrusted=%.2fs retained=%s",
                        TruckSafety::name(decision.mode), decision.reason,
                        safety_input.path_valid ? "valid" : "invalid",
                        telemetry.clearance_m, ego_v, cte, epsi, decision.speed_cap_mps,
                        has_cipo ? std::min(telemetry.clearance_m,cipo_dist) : telemetry.clearance_m,
                        has_cipo ? "yes":"no",
                        r->lateral.path_reason, r->lateral.path_points, r->lateral.path_inliers,
                        safety_input.recovery_path_valid ? "strong" : "weak",
                        decision.path_held ? "yes" : "no", decision.path_age_s,
                        decision.recovery_path_issue, decision.recovery_untrusted_s,
                        decision.path_retained ? "yes" : "no");
                last_safety_mode = decision.mode;
                last_safety_reason = decision.reason;
                last_safety_log = safety_input.now_s;
            }
            if (reference_tracking && (!aligned_state || safety_input.now_s-last_path_log>=1.0)) {
                VP_INFO("[TruckPath] stamp=%.3f image_stamp=%.3f source_age=%.3fs image_dt=%.3fs "
                        "pose=%s sync=%s pose_before=%s state_age=%.3fs safety_age=%.3fs "
                        "near=%s history=%s rmse=%.3fm sigma=%.3fm observed=[%.1f,%.1f]m "
                        "innovation=%.3fm/%.3frad wheelbase=%.3fm rear_offset=%.3fm steer=%.4frad",
                    safety_input.now_s,source_stamp,source_age,r->image_dt_s,
                    aligned_state ? "aligned":"missing",sync_reason,captured_state.pose.valid ? "yes":"no",
                    current_state.age_s,telemetry.age_s,r->lateral.nearfield_trusted ? "trusted":"uncertain",
                    r->lateral.history_used ? "yes":"no",r->lateral.fit_rmse_m,r->lateral.cte_stddev_m,
                    r->lateral.path_x_min_m,r->lateral.path_x_max_m,
                    safety_input.reference_innovation_m,safety_input.reference_innovation_yaw_rad,
                    current_state.wheelbase_m,current_state.rear_axle_offset_m,plan.steering.front());
                if (const double curve_cap=planner.curve_cap(r->lateral.reference,ego_v,current_state.yaw_rate_radps); curve_cap<1e8)
                    VP_INFO("[CurvePreview] cap=%.2fm/s ego=%.2fm/s yaw_rate=%.3f",curve_cap,ego_v,current_state.yaw_rate_radps);
                last_path_log=safety_input.now_s;
            }

            VP_INFO(
                "plan: tyre=%.4f rad  accel=%.3f m/s²  |  cte=%.2fm(raw=%.2fm) cte_dot=%+.2fm/s  epsi=%.3f epsi_dot=%+.3frad/s  kappa=%.4f  |  cipo=%s  dist=%.1f m  vel=%+.2f m/s",
                plan.steering.empty() ? 0.0 : plan.steering.front(),
                plan.acceleration,
                cte,
                raw_cte,
                -r->lateral.cte_rate_mps,
                epsi,
                -r->lateral.yaw_rate_rps,
                kappa,
                has_cipo ? "true" : "false",
                cipo_dist,
                ego_v);

            if (reference_tracking)
                vehicle_interface->write_control(plan.steering.front(),plan.acceleration,
                    std::min({cfg.speed_limit,decision.speed_cap_mps,
                              planner.curve_cap(r->lateral.reference,ego_v,current_state.yaw_rate_radps)}),source_stamp);
            else {
                if (cfg.truck_safety.enabled)
                    vehicle_interface->write_speed_cap(std::min(cfg.speed_limit,decision.speed_cap_mps));
                vehicle_interface->write(plan.steering.empty() ? 0.0 : plan.steering.front(),plan.acceleration);
            }
            // Camera overlays belong to the acquisition pose. Control above
            // uses the motion-compensated reference at the current pose.
            if (reference_tracking && (visualization_enabled || cfg.rrd_on)) r->lateral=captured_lateral;
            cv::Mat viz;  // output visualization image (empty when viz is off)
            if (visualization_enabled)
            {
                if (debug_viz)
                {
                    // annotate_frame() draws inplace
                    viz = cfg.rrd_on ? resized.clone() : resized;
                    vd::visualize(viz, *r, source_label(cfg.source), cfg.wheel_dir, pipeline.H_world2resized());
                    display_frame = viz;
                }
                else
                {
                    display_frame = visualization.build_frame(resized, *r, plan, ego_v, pipeline.H_resized(), cfg.speed_limit);
                    viz = display_frame;
                }
            }

            // Submit all required logging params to single logger func
            if (cfg.rrd_on)
                logging::Rerun::log_frame(r->frame_id, frame, warped, resized, *r, plan, ego_v, viz);
        }
        if (visualization_enabled)
        {
            visualization.render_frame(display_frame);
        }
    }

    if (cfg.rrd_on) logging::Rerun::shutdown();  // flush & close .rrd

    // stop() returns true on a clean shutdown; translate that to a 0 exit code
    // so VisionPilot can be supervised as a batch/oneshot job (a successful run
    // must not exit non-zero).
    return visualization.stop() ? 0 : 1;
}

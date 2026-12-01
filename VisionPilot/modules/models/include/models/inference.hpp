#pragma once

#include <fusion/lateral_fusion.hpp>
#include <fusion/longitudinal_fusion.hpp>
#include <models/auto_drive.hpp>
#include <models/auto_steer.hpp>
#include <models/auto_speed.hpp>
#include <opencv2/core.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <filesystem>
#include <functional>

namespace visionpilot::engine {
class OnnxEngine;
}

namespace visionpilot::models {

struct Config {
    std::string precision    = "fp32";
    bool        fusion_debug = false;
    float       cte_bias_m   = 0.0f;  // camera mounting offset [m] — subtracted from raw CTE before filter
    float       reference_x_m = -1.0f; // negative: closest waypoint; zero: ego/bumper origin
    bool        robust_path = false;
    float       path_memory_s = 15.f, max_observed_range_m = 45.f, near_line_span_m = 12.f;
    // Reject only a sustained material reference-path displacement.  These are
    // intentionally configurable because truck camera/path behaviour differs
    // from the passenger-car reference data.
    float       temporal_jump_threshold_m = .8f;
    float       temporal_candidate_delta_m = .25f;
    float       temporal_candidate_stable_s = .55f;
    // Window-collapse guard; 0 keeps the legacy acceptance rule.
    float       window_collapse_ratio = 0.f, collapse_candidate_stable_s = 3.f;
    float       retain_min_span_m = 8.f;
};

struct LatencyStats {
    double pre{0}, ad{0}, as{0}, asp{0}, wall{0};

    void update(double pre_, double ad_, double as_, double asp_, double wall_);
    void print() const;
    void reset();
};

struct InferenceFrameResult {
    uint64_t    frame_id = 0;
    double      wall_ms  = 0;
    double      pre_ms   = 0;
    double      ad_ms    = 0;
    double      as_ms    = 0;
    double      asp_ms   = 0;
    double      source_stamp_s = -1.0, image_dt_s = 0.1;
    visionpilot::Pose2D source_pose;

    AutoDriveOutput              auto_drive;
    AutoSteerOutput              auto_steer;
    AutoSpeedOutput              auto_speed;
    fusion::CIPOFusionEstimate   cipo;
    fusion::LateralFusionEstimate  lateral;
};

// Two-frame buffer → parallel ONNX → longitudinal + lateral fusion.
class InferencePipeline {
public:
    InferencePipeline(engine::OnnxEngine& engine, const Config& cfg);

    // nullopt until two frames collected (AutoDrive needs t-1 and t).
    // warped  : BEV 1024×512 image → AutoDrive only.
    // resized : plain-resized 1024×512 image → AutoSteer + AutoSpeed.
    //           If empty, falls back to warped for all networks (legacy behaviour).
    std::optional<InferenceFrameResult> process(const cv::Mat& warped,
                                                const cv::Mat& resized = {},
                                                double source_stamp_s = -1.0,
                                                const visionpilot::Pose2D& source_pose = {});

    // Resolve the acquisition pose after inference, when the independent
    // vehicle-state subscriber has received the matching physics frame.
    void set_pose_provider(std::function<visionpilot::Pose2D(double)> provider)
    { pose_provider_ = std::move(provider); }

    // Compute and apply H_resized to both fusion modules so that AutoSteer /
    // AutoSpeed outputs are projected correctly when they run on a resized
    // (non-BEV) image.  Call once after the first preprocess() when using
    // the resized routing.
    //   C        : raw-camera → warped-BEV homography (from ImagePreprocessor)
    //   raw_size : original frame dimensions before top-crop + resize
    void set_H_resized(const cv::Mat& H, cv::Size raw_size);

    // H that maps resized-image pixel → world (set after set_H_resized()).
    // Empty until set_H_resized() is called.
    const cv::Mat& H_resized() const { return H_resized_; }

    // Inverse of H_resized: world → resized-image pixel.
    // Used by both debug and production visualizers for path projection.
    const cv::Mat& H_world2resized() const { return H_world2resized_; }

    void reset();
    const LatencyStats& latency() const { return stats_; }
    void reset_lateral_tracking() { lat_fusion_.reset(); }

private:
    cv::Mat H_resized_;
    cv::Mat H_world2resized_;
    AutoDrive          auto_drive_;
    AutoSteer          auto_steer_;
    AutoSpeed          auto_speed_;
    fusion::LongitudinalFusion long_fusion_;
    fusion::LateralFusion      lat_fusion_;
    LatencyStats       stats_;
    uint64_t           frame_count_ = 0;

    cv::Mat prev_frame_;
    cv::Mat curr_frame_;
    int     frame_buf_count_ = 0;
    double last_source_stamp_s_ = -1.0;
    std::function<visionpilot::Pose2D(double)> pose_provider_;
};

}  // namespace visionpilot::models

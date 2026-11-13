#pragma once

#include <models/auto_drive.hpp>
#include <models/auto_steer.hpp>
#include <opencv2/core.hpp>
#include <common/reference_path.hpp>
#include <random>
#include <string>
#include <vector>

namespace visionpilot::fusion {

// ─── Output struct ────────────────────────────────────────────────────────────
//
//  Axis convention throughout:
//    x = forward  [m]
//    y = lateral  [m, positive = left]
//
struct LateralFusionEstimate {
    bool valid = false;

    // ── Particle-filter tracked outputs (ready for planning) ──────────────────
    // Path-minus-ego quantities; negate CTE/yaw before calling Planner.
    float cte_m          = 0.f;   // path lateral offset [m]; +ve = path left of ego
    float cte_rate_mps   = 0.f;   // d(cte)/dt [m/s]
    float yaw_rad        = 0.f;   // yaw error [rad];  +ve = path heading left
    float yaw_rate_rps   = 0.f;   // d(yaw)/dt [rad/s]
    float cte_stddev_m   = 0.f;
    float yaw_stddev_rad = 0.f;

    float curvature      = 0.f;   // fused curvature [1/m]; +ve = left turn
    float curv_stddev    = 0.f;

    // ── Raw intermediates for debug / downstream use ───────────────────────────
    bool  path_valid         = false;  // RANSAC polynomial fit succeeded
    const char* path_reason  = "model_invalid";
    float raw_cte_m          = 0.f;   // path offset at closest observed waypoint
    float raw_yaw_rad        = 0.f;   // path heading at closest observed waypoint
    float yaw_pair_rad       = 0.f;   // adjacent-pair heading at x=0 (the pre-chord value; diagnostics only)
    float raw_path_curvature = 0.f;   // κ sampled along fitted path (median)
    float raw_ad_curvature   = 0.f;   // curvature_raw from AutoDrive (scaled)
    int   path_inliers       = 0;     // RANSAC inlier count
    int   path_points        = 0;     // world points projected from waypoints
    // Fitted polynomial y = path_a·x² + path_b·x + path_c  (world frame)
    float path_a = 0.f, path_b = 0.f, path_c = 0.f;
    // Forward extent of RANSAC inliers [m] — cap path visualization / MPC samples
    float path_x_min_m = 0.f;
    float path_x_max_m = 0.f;
    // Truck reference: explicit sampled geometry, never reconstructed from CTE.
    std::vector<visionpilot::PathPoint> reference, raw_reference;
    visionpilot::Pose2D reference_pose;
    double reference_stamp_s = -1.0;
    bool nearfield_trusted = true;
    bool history_used = false;
    // True only on a rejected frame that still carries a well-supported
    // earlier reference (see Config::window_collapse_ratio). The safety layer
    // may keep following that motion-compensated path for a bounded time.
    bool path_retained = false;
    float fit_rmse_m = 0.f;
};

// Move a captured reference to the pose at which the command will be issued.
void rebase_reference(LateralFusionEstimate& reference, const visionpilot::Pose2D& target);

// ─── LateralFusion ────────────────────────────────────────────────────────────
//
//  Per-frame lateral pipeline:
//    1. Project AutoSteer waypoints to world via H (matches video_visualization.py):
//       xp is (1,64): col = fixed image row (y = linspace).
//       u = xp[i] * 1024, v = image row i; mask with h_vector >= 0.5.
//    2. 2nd-order polynomial RANSAC on world points:
//         y_lateral = a·x² + b·x + c
//       → CTE = c, Yaw = atan(b), Curvature = median κ(x) at waypoint x in [curv_x_min, curv_x_max]
//    3. CTE/Yaw particle filter: state [cte, cte_dot, epsi, epsi_dot],
//       constant-velocity predict; measure cte/epsi when path is valid.
//    4. Curvature particle filter: state [curv], fuses
//       a) path curvature from step-2  (when path_valid)
//       b) AutoDrive curvature_raw * ad_curvature_scale  (when drive.valid)
//
class LateralFusion {
public:
    struct Config {
        int   n_particles            = 300;
        float dt_s                   = 0.10f;   // nominal dt; overridden per-call

        // Process noise (scaled by dt internally)
        float proc_noise_cte_m         = 0.02f;   // small position walk on top of CV model
        float proc_noise_cte_rate_mps  = 0.15f;   // cte_dot random-walk [m/s²-ish]
        float proc_noise_yaw_rad       = 0.005f;
        float proc_noise_yaw_rate_rps  = 0.05f;   // epsi_dot random-walk
        float proc_noise_curv          = 0.002f;

        // Camera mounting offset compensation.  Set to the observed steady-state
        // CTE on a straight road (camera not at vehicle centreline).
        // Subtracted from raw polynomial CTE before it enters the particle filter.
        float cte_bias_m             = 0.0f;
        float reference_x_m          = -1.0f; // <0: closest observation; >=0: fixed reference
        bool robust_path = false;
        float path_memory_s = 15.f;
        float max_observed_range_m = 45.f;
        float near_line_span_m = 12.f;
        float temporal_jump_threshold_m = .8f;
        float temporal_candidate_delta_m = .25f;
        float temporal_candidate_stable_s = .55f;
        // Window-collapse guard (0 disables, which keeps the previous behaviour).
        // When a candidate that disagrees with the motion-compensated reference
        // also spans less than ratio * the previous fit's span, it must stay
        // consistent for collapse_candidate_stable_s before it replaces the
        // reference and clears the history. Only references whose last fit
        // spanned at least retain_min_span_m are reported as retainable.
        float window_collapse_ratio = 0.f;
        float collapse_candidate_stable_s = 3.f;
        float retain_min_span_m = 8.f;
        // The motion-compensated reference must still reach this far ahead of
        // the truck, otherwise the pure-pursuit lookahead would leave it.
        float retain_min_ahead_m = 6.f;


        // Measurement 1-sigma
        float meas_noise_cte_m       = 0.15f;   // tighter now that CTE is at x_min (not extrapolated)
        float meas_noise_yaw_rad     = 0.05f;
        float meas_noise_curv_path   = 0.005f;  // AutoSteer polynomial curvature
        float meas_noise_curv_ad     = 0.010f;  // AutoDrive curvature (scaled)

        // RANSAC polynomial fit
        // thresh raised 0.20→0.25 m: AutoSteer waypoints spread more laterally
        // in close-following / occlusion scenarios; 20cm was too tight.
        // min_inliers lowered 20→15: requiring 70% consensus from ~28 pts was
        // too strict when a lead vehicle scatters some waypoints. 54% is still
        // majority agreement and keeps bad fits from passing.
        float ransac_thresh_m        = 0.20f;   // lateral inlier tolerance [m]
        int   ransac_iters           = 80;      // more iterations → better coverage in occlusion
        int   ransac_min_pts         = 5;       // min projected points to attempt fit

        // curvature_raw × scale → physical κ [1/m] (CURV_SCALE = 0.21 in training).
        float ad_curvature_scale     = 0.21f;
        int   ransac_min_inliers     = 12;      // reject path fit if fewer inliers
        float max_abs_cte_m          = 3.0f;    // reject RANSAC fits with |cte| > 3m (full lane width guard)
        float curv_x_min_m           = 3.f;     // κ sampled only at waypoint x ≥ this
        float curv_x_max_m           = 25.f;    // κ sampled only at waypoint x ≤ this

        // Same YAML used by LongitudinalFusion (shared config field).
        bool debug = false;
    };

    LateralFusion();
    explicit LateralFusion(Config cfg);

    LateralFusionEstimate update(
        const models::AutoSteerOutput& steer,
        const models::AutoDriveOutput& drive,
        float dt_s = -1.f,
        const visionpilot::Pose2D& pose = {}
    );

    void reset();

    // Override the internal H matrix used to project AutoSteer waypoints to
    // world space.  Call once after construction when the network runs on a
    // non-BEV image (e.g. plain-resized frame) that requires a different H.
    void set_H(const cv::Mat& H) { H_ = H.clone(); }

private:
    LateralFusionEstimate update_reference(const models::AutoSteerOutput& steer,
                                          float dt, const visionpilot::Pose2D& pose);
    struct RememberedPoint { visionpilot::PathPoint world; double stamp_s; };
    std::vector<RememberedPoint> observations_;
    LateralFusionEstimate previous_reference_;
    double reference_time_s_ = 0.0;
    double candidate_since_s_ = -1.0;
    std::vector<visionpilot::PathPoint> candidate_reference_;
    visionpilot::Pose2D candidate_pose_;
    // ── Path processing ───────────────────────────────────────────────────────
    struct WorldPt { float x, y; };   // x = forward [m], y = lateral [m, +left]

    struct PathParams {
        bool  valid     = false;
        const char* reason = "insufficient_points";
        float a         = 0.f;        // y = a·x² + b·x + c
        float b         = 0.f;
        float c         = 0.f;
        float cte_m     = 0.f;        // = c
        float yaw_rad   = 0.f;        // = atan(b)
        float curvature = 0.f;        // median κ(x) along path
        int   inliers   = 0;
        float x_min_m   = 0.f;        // min forward x among fit points (inliers)
        float x_max_m   = 0.f;        // max forward x among fit points (inliers)
    };

    std::vector<WorldPt> project_waypoints(const models::AutoSteerOutput& steer) const;
    PathParams           fit_ransac(const std::vector<WorldPt>& pts) const;
    static PathParams    fit_quadratic(const std::vector<WorldPt>& pts,
                                       float curv_x_min_m, float curv_x_max_m);
    static float         eval_quad(float a, float b, float c, float x);
    static float         curvature_at_x(float a, float b, float x);
    static float         sample_path_curvature(const std::vector<WorldPt>& pts,
                                               float a, float b,
                                               float x_min_m, float x_max_m);

    // Project a single image point (u,v) → (x_forward [m], y_lateral [m])
    static std::pair<float, float> project_world(const cv::Mat& H, float u, float v);

    // ── CTE / Yaw particle filter  [cte, cte_dot, epsi, epsi_dot] ─────────────
    struct CYParticle { float cte, cte_dot, yaw, yaw_dot, log_w; };
    void  cy_predict(float dt);
    void  cy_update(float meas_cte, float noise_cte,
                    float meas_yaw, float noise_yaw);
    void  cy_resample();
    float cy_eff_n() const;
    void  cy_init(float cte, float yaw);

    // ── Curvature particle filter  [state: curvature] ────────────────────────
    struct KParticle { float curv, log_w; };
    void  k_predict(float dt);
    void  k_update(float meas, float noise);
    void  k_resample();
    float k_eff_n() const;
    void  k_init(float curv);

    // ── Shared helpers ────────────────────────────────────────────────────────
    static float gauss_loglik(float z, float mean, float sigma);

    template<typename P>
    std::vector<float> linear_weights(const std::vector<P>& ps) const;

    template<typename P>
    void systematic_resample(std::vector<P>& particles);

    Config cfg_;

    std::vector<CYParticle> cy_;
    bool                    cy_init_ = false;

    std::vector<KParticle>  k_;
    bool                    k_init_  = false;

    std::mt19937 rng_;
    // DO NOT MODIFY! VisionPilot model-view homography (1024x512 pixel -> world). Zenseact Open Dataset
    cv::Mat H_ = (cv::Mat_<double>(3, 3) <<
                      0.00209514907, -0.000941721466, -9.24906396,
                      0.00662758637, -0.000352940531, -3.33396502,
                      0.000120077371, -0.00411343505, 1.0
        );
};

}  // namespace visionpilot::fusion

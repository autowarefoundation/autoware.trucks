#pragma once

#include <common/types.hpp>
#include <algorithm>
#include <limits>

// App-level wiring of the path-retention flag, kept here so it can be tested.
inline bool retained_path_flag(bool reference_tracking, bool aligned, bool path_valid, bool fusion_retained)
{
    return reference_tracking && aligned && !path_valid && fusion_retained;
}
// How old (since the last accepted fit) the reference may be for steering.
inline double path_steering_age_limit_s(bool retained, double retain_s)
{
    return retained ? std::max(1.2, retain_s) : 1.2;
}

struct TruckSafetyConfig {
    bool enabled = false;
    double warn_cte_m = 0.80, warn_epsi_rad = 0.20;
    double stop_cte_m = 1.40, stop_epsi_rad = 0.35;
    double resume_cte_m = 0.45, resume_epsi_rad = 0.10;
    double recovery_cte_m = 2.80, recovery_epsi_rad = 0.50;
    double limited_speed_mps = 1.0, recovery_speed_mps = 0.40;
    double recovery_large_error_speed_mps = 0.25;
    double path_loss_grace_s = 0.80, path_hold_decel_mps2 = 0.50;
    // Bounded extension of the path-loss grace while the fusion reports a
    // retainable earlier reference (0 disables). The truck crawls on that
    // motion-compensated path and stops as before once either bound is spent.
    double path_retain_s = 0.0, path_retain_distance_m = 12.0, path_retain_speed_mps = 0.80;
    double recovery_path_grace_s = 0.80;
    // brake_mps2 is the deceleration this layer COMMANDS (Stopped/Recovering/Limited).
    // brake_capability_mps2 is what the truck is ASSUMED able to do when sizing the
    // stopping distance (front_blocked, camera emergency, approach cap). 0 = use brake_mps2.
    double brake_mps2 = 2.0, recovery_accel_mps2 = 0.30;
    double brake_capability_mps2 = 0.0;
    // Deceleration commanded while LIMITED and above limited_speed_mps (0 = legacy: brake_mps2, i.e. a
    // full pedal in the Bridge). Stopped/Recovering and every hazard stop keep using brake_mps2.
    double limited_decel_mps2 = 0.0;
    // Graded LIMITED speed cap (0 = legacy: always limited_speed_mps). With reason lane_warning the cap runs
    // linearly from limited_warn_speed_mps at the warning thresholds to limited_stop_speed_mps at the stop
    // thresholds (the larger of the cte and epsi fractions). nearfield_speed_mps caps nearfield_uncertain.
    // Warning/stop thresholds are unchanged; limited_speed_mps <= limited_stop <= limited_warn.
    double limited_warn_speed_mps = 0.0, limited_stop_speed_mps = 0.0, nearfield_speed_mps = 0.0;
    double capability_mps2() const { return brake_capability_mps2 > 0.0 ? brake_capability_mps2 : brake_mps2; }
    double steering_limit_rad = 0.18;
    double stable_s = 1.0, stop_hold_s = 1.0, presteer_s = 1.2;
    double collision_cooldown_s = 2.0, telemetry_timeout_s = 1.0;
    double front_margin_m = 1.0, reaction_s = 0.6, restart_clearance_m = 3.0;
    double approach_buffer_s = 2.0;
    double cipo_confirm_s = 0.30;
    double recovery_total_timeout_s = 120.0, recovery_total_distance_m = 20.0;
    double progress_timeout_s = 8.0;
    void validate() const;
};

class TruckSafety {
public:
    enum class Mode { Normal, Limited, Stopped, Recovering };
    struct Input {
        double now_s = 0.0, speed_mps = 0.0;
        double cte_m = 0.0, epsi_rad = 0.0, curvature = 0.0;
        bool lane_error_trusted = true;
        bool path_steering_valid = false;
        double path_steering_rad = 0.0;
        bool reference_tracking = false;
        bool reference_aligned = true;
        double reference_innovation_m = 0.0, reference_innovation_yaw_rad = 0.0;
        bool path_valid = false, telemetry_valid = false;
        // The fusion rejected this frame but still carries a wide, trusted
        // earlier reference that has been moved to the current pose.
        bool path_retained = false;
        // Fresh fit quality and raw errors, independent of the filter's history.
        bool recovery_path_valid = false;
        double path_cte_m = 0.0, path_epsi_rad = 0.0;
        double telemetry_age_s = std::numeric_limits<double>::infinity();
        double clearance_m = 0.0, pitch_rad = 0.0, roll_rad = 0.0;
        double collision_age_s = -1.0;
        bool has_cipo = false;
        double cipo_distance_m = 150.0;
    };
    struct Decision {
        Mode mode;
        const char* reason;
        double speed_cap_mps;
        bool path_held = false;
        double path_age_s = 0.0;
        const char* recovery_path_issue = "ok";
        double recovery_untrusted_s = 0.0;
        bool path_retained = false;
    };

    explicit TruckSafety(TruckSafetyConfig config);
    Decision update(const Input& input);
    void apply(Plan& plan, const Input& input, double wheelbase_m);
    static const char* name(Mode mode);

private:
    bool stable(bool condition, double now);
    void stop(const char* reason, double now);
    double recovery_speed(const Input& input) const;
    double limited_cap(const Input& input) const;
    TruckSafetyConfig cfg_;
    Mode mode_ = Mode::Stopped;
    const char* reason_ = "startup";
    double since_ = -1.0, stable_since_ = -1.0, last_time_ = -1.0;
    double recovery_start_ = 0.0;
    double best_cte_ = 0.0, best_epsi_ = 0.0, best_preview_ = 0.0, last_progress_ = 0.0;
    double session_start_ = -1.0, session_distance_ = 0.0;
    bool recovery_failed_ = false;
    double limited_cap_now_ = 0.0;
    bool have_path_ = false, path_hold_ = false, path_retained_extended_ = false;
    bool retained_active_ = false;
    double path_loss_distance_m_ = 0.0, retained_target_speed_ = 0.0;
    double last_path_time_ = -1.0, path_loss_since_ = -1.0, path_good_since_ = -1.0;
    double path_hold_speed_ = 0.0, last_steering_rad_ = 0.0;
    double recovery_path_since_ = -1.0, previous_path_cte_ = 0.0, previous_path_epsi_ = 0.0;
    double recovery_untrusted_since_ = -1.0, last_trusted_recovery_path_ = -1.0;
    bool recovery_large_error_ = false;
    double cipo_since_ = -1.0, last_cipo_time_ = -1.0;
    double last_cipo_distance_ = 0.0;
};

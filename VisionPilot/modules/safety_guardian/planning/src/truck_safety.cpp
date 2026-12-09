#include <cstring>
#include <planning/truck_safety.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>

void TruckSafetyConfig::validate() const
{
    for (double value : {warn_cte_m, warn_epsi_rad, stop_cte_m, stop_epsi_rad,
             resume_cte_m, resume_epsi_rad, recovery_cte_m, recovery_epsi_rad,
             limited_speed_mps, recovery_speed_mps, brake_mps2, recovery_accel_mps2,
             recovery_large_error_speed_mps, path_loss_grace_s, path_hold_decel_mps2,
             recovery_path_grace_s,
             steering_limit_rad, stable_s, stop_hold_s, presteer_s,
             collision_cooldown_s, telemetry_timeout_s, front_margin_m, reaction_s,
             restart_clearance_m, approach_buffer_s, cipo_confirm_s,
             recovery_total_timeout_s, recovery_total_distance_m,
             progress_timeout_s}) {
        if (!std::isfinite(value) || value <= 0.0)
            throw std::invalid_argument("truck_safety values must be finite and positive");
    }
    if (!(resume_cte_m < warn_cte_m && warn_cte_m < stop_cte_m
          && stop_cte_m <= recovery_cte_m && resume_epsi_rad < warn_epsi_rad
          && warn_epsi_rad < stop_epsi_rad && stop_epsi_rad <= recovery_epsi_rad
          && recovery_speed_mps <= limited_speed_mps
          && recovery_large_error_speed_mps <= recovery_speed_mps
          && path_hold_decel_mps2 <= brake_mps2
          && restart_clearance_m > front_margin_m
          && recovery_total_timeout_s > presteer_s + 2.0 * stable_s
          && recovery_path_grace_s < progress_timeout_s))
        throw std::invalid_argument("inconsistent truck_safety thresholds or recovery limits");
    if (!std::isfinite(limited_decel_mps2) || limited_decel_mps2 < 0.0 || limited_decel_mps2 > brake_mps2)
        throw std::invalid_argument("limited_decel_mps2 must be within [0, brake_mps2]");
    if (!std::isfinite(brake_capability_mps2) || brake_capability_mps2 < 0.0)
        throw std::invalid_argument("brake_capability_mps2 must be finite and non-negative");
    if (!std::isfinite(limited_warn_speed_mps) || !std::isfinite(limited_stop_speed_mps)
        || !std::isfinite(nearfield_speed_mps) || limited_warn_speed_mps < 0.0 || limited_stop_speed_mps < 0.0
        || nearfield_speed_mps < 0.0)
        throw std::invalid_argument("graded LIMITED speeds must be finite and non-negative");
    if (limited_warn_speed_mps > 0.0
        && !(limited_speed_mps <= limited_stop_speed_mps && limited_stop_speed_mps <= limited_warn_speed_mps))
        throw std::invalid_argument("graded LIMITED speeds need limited_speed <= limited_stop <= limited_warn");
    if (nearfield_speed_mps > 0.0 && nearfield_speed_mps < limited_speed_mps)
        throw std::invalid_argument("nearfield_speed_mps must be at least limited_speed_mps");
    if (!std::isfinite(path_retain_s) || !std::isfinite(path_retain_distance_m)
        || !std::isfinite(path_retain_speed_mps) || path_retain_s < 0.0
        || path_retain_distance_m < 0.0 || path_retain_speed_mps < 0.0)
        throw std::invalid_argument("path_retain values must be finite and non-negative");
    if (path_retain_s > 0.0
        && !(path_retain_s > path_loss_grace_s && path_retain_distance_m > 0.0
             && path_retain_speed_mps > 0.0 && path_retain_speed_mps <= limited_speed_mps))
        throw std::invalid_argument("inconsistent truck_safety path retention limits");
}

TruckSafety::TruckSafety(TruckSafetyConfig config) : cfg_(config)
{
    if (cfg_.enabled) cfg_.validate();
}

const char* TruckSafety::name(Mode mode)
{
    switch (mode) {
    case Mode::Normal: return "NORMAL";
    case Mode::Limited: return "LIMITED";
    case Mode::Stopped: return "STOPPED";
    case Mode::Recovering: return "RECOVERING";
    }
    return "UNKNOWN";
}

bool TruckSafety::stable(bool condition, double now)
{
    if (!condition) { stable_since_ = -1.0; return false; }
    if (stable_since_ < 0.0) stable_since_ = now;
    return now - stable_since_ >= cfg_.stable_s;
}

void TruckSafety::stop(const char* reason, double now)
{
    if (mode_ != Mode::Stopped || since_ < 0.0) since_ = now;
    mode_ = Mode::Stopped;
    reason_ = reason;
    stable_since_ = -1.0;
}

double TruckSafety::limited_cap(const Input& in) const
{
    if (std::strcmp(reason_, "nearfield_uncertain") == 0 && cfg_.nearfield_speed_mps > 0.0)
        return cfg_.nearfield_speed_mps;
    if (std::strcmp(reason_, "lane_warning") == 0 && cfg_.limited_warn_speed_mps > 0.0) {
        const double fraction_cte = (std::abs(in.cte_m) - cfg_.warn_cte_m) / (cfg_.stop_cte_m - cfg_.warn_cte_m);
        const double fraction_epsi = (std::abs(in.epsi_rad) - cfg_.warn_epsi_rad)
            / (cfg_.stop_epsi_rad - cfg_.warn_epsi_rad);
        const double fraction = std::clamp(std::max(fraction_cte, fraction_epsi), 0.0, 1.0);
        return cfg_.limited_warn_speed_mps + fraction * (cfg_.limited_stop_speed_mps - cfg_.limited_warn_speed_mps);
    }
    return cfg_.limited_speed_mps;
}

double TruckSafety::recovery_speed(const Input& in) const
{
    const bool large_error = mode_ == Mode::Recovering ? recovery_large_error_
        : std::abs(in.cte_m) > cfg_.stop_cte_m || std::abs(in.epsi_rad) > cfg_.stop_epsi_rad;
    return large_error
        ? cfg_.recovery_large_error_speed_mps : cfg_.recovery_speed_mps;
}

TruckSafety::Decision TruckSafety::update(const Input& in)
{
    if (!cfg_.enabled) return {Mode::Normal, "disabled", std::numeric_limits<double>::infinity()};
    if (std::isfinite(in.now_s) && last_time_ >= 0.0 && in.now_s < last_time_ - 1e-6) {
        // A new simulation episode (or a caller changing clock epochs) makes
        // every stored deadline invalid. Restart safely and confirm the path
        // again rather than retaining future-valued stop/recovery timestamps.
        *this = TruckSafety(cfg_);
    }
    const double elapsed = last_time_ < 0.0 ? 0.0 : std::max(0.0, in.now_s - last_time_);
    last_time_ = in.now_s;
    if (since_ < 0.0) since_ = in.now_s;
    const double cte = std::abs(in.cte_m), epsi = std::abs(in.epsi_rad);
    const bool recovered = cte <= cfg_.resume_cte_m && epsi <= cfg_.resume_epsi_rad;
    const double preview_error = std::abs(in.cte_m + 5.0 * std::sin(in.epsi_rad));
    const bool finite = std::isfinite(in.now_s) && std::isfinite(in.speed_mps)
        && std::isfinite(in.cte_m) && std::isfinite(in.epsi_rad) && std::isfinite(in.curvature)
        && (!in.has_cipo || (std::isfinite(in.cipo_distance_m) && in.cipo_distance_m >= 0.0));
    const double speed = std::abs(in.speed_mps);
    // Include braking/coasting after any interrupted recovery in the budget.
    if (session_start_ >= 0.0) session_distance_ += speed * elapsed;
    if (path_loss_since_ >= 0.0) path_loss_distance_m_ += speed * elapsed;
    const double stop_distance = cfg_.front_margin_m + speed * cfg_.reaction_s
        + speed * speed / (2.0 * cfg_.capability_mps2());
    const double gap = in.has_cipo ? std::min(in.clearance_m, in.cipo_distance_m)
                                  : in.clearance_m;
    // A single neural target flicker previously latched a full stop even with
    // clear physical rays. Slow immediately, confirm consistent camera-only
    // targets briefly, and preserve immediate ray/close-target emergency stops.
    const bool camera_target=in.has_cipo && std::isfinite(in.cipo_distance_m) && in.cipo_distance_m>=0;
    if(camera_target) {
        const double jump=std::abs(in.cipo_distance_m-last_cipo_distance_);
        if(cipo_since_<0 || in.now_s-last_cipo_time_>cfg_.cipo_confirm_s+.15 || jump>5.)
            cipo_since_=in.now_s;
        last_cipo_time_=in.now_s;last_cipo_distance_=in.cipo_distance_m;
    } else { cipo_since_=-1.;last_cipo_time_=-1.; }
    const double urgent_camera_distance=cfg_.front_margin_m+speed*.5
        +speed*speed/(2.*cfg_.capability_mps2());
    const bool camera_emergency=camera_target && in.cipo_distance_m<=stop_distance
        && (in.cipo_distance_m<=urgent_camera_distance || in.now_s-cipo_since_>=cfg_.cipo_confirm_s);
    const bool front_blocked=!std::isfinite(gap) || in.clearance_m<=stop_distance || camera_emergency;

    // One bad frame must not erase a usable turn. Bound both the time since
    // the last valid fit and an entire flapping episode; isolated good frames
    // cannot renew the grace period indefinitely.
    if (in.path_valid) {
        have_path_ = true;
        last_path_time_ = in.now_s;
        if (path_good_since_ < 0.0) path_good_since_ = in.now_s;
        // A retained episode that ends with an accepted fit is a fresh start:
        // a later reject gets the ordinary grace measured from here, not from
        // the long-past original loss.
        if (retained_active_) {
            path_loss_since_ = in.now_s;
            path_loss_distance_m_ = 0.0;
        }
        if (in.now_s - path_good_since_ >= cfg_.stable_s) path_loss_since_ = -1.0;
    } else {
        path_good_since_ = -1.0;
        if (path_loss_since_ < 0.0) {
            path_loss_since_ = in.now_s;
            path_loss_distance_m_ = 0.0;
            path_hold_speed_ = mode_ == Mode::Normal ? speed
                : std::min(speed, mode_ == Mode::Recovering
                    ? recovery_speed(in) : cfg_.limited_speed_mps);
        }
    }
    const double path_age = have_path_ ? std::max(0.0, in.now_s - last_path_time_)
                                     : std::numeric_limits<double>::infinity();
    const bool grace_loss = !in.path_valid && have_path_ && mode_ != Mode::Stopped
        && path_age <= cfg_.path_loss_grace_s
        && in.now_s - path_loss_since_ <= cfg_.path_loss_grace_s;
    // Optional bounded extension: only while the fusion vouches for a wide,
    // trusted earlier reference, and only for a limited time and distance.
    const bool retained = cfg_.path_retain_s > 0.0 && in.path_retained && !in.path_valid
        && have_path_ && mode_ != Mode::Stopped && path_loss_since_ >= 0.0
        && in.now_s - path_loss_since_ <= cfg_.path_retain_s
        && path_loss_distance_m_ <= cfg_.path_retain_distance_m;
    const bool short_loss = grace_loss || retained;
    path_retained_extended_ = retained && !grace_loss;
    retained_active_ = retained;
    path_hold_ = false;

    // Recovery needs a strong, continuously observed fit. Require agreement
    // with the tracker and reject jumps while stationary before authorizing
    // movement, particularly in the enlarged lateral recovery envelope.
    const bool recovery_sample = in.path_valid && in.recovery_path_valid
        && std::isfinite(in.path_cte_m) && std::isfinite(in.path_epsi_rad)
        && (in.reference_tracking
            ? std::isfinite(in.reference_innovation_m)
                && std::isfinite(in.reference_innovation_yaw_rad)
                && std::abs(in.reference_innovation_m) <= .40
                && std::abs(in.reference_innovation_yaw_rad) <= .10
            : std::abs(in.path_cte_m - in.cte_m) <= .40
                && std::abs(in.path_epsi_rad - in.epsi_rad) <= .10);
    bool recovery_jump = false;
    if (!recovery_sample) recovery_path_since_ = -1.0;
    else {
        recovery_jump = in.reference_tracking
            ? std::abs(in.reference_innovation_m) > .35
                || std::abs(in.reference_innovation_yaw_rad) > .10
            : recovery_path_since_ >= 0.0
                && (std::abs(in.path_cte_m - previous_path_cte_) > .35
                    || std::abs(in.path_epsi_rad - previous_path_epsi_) > .10);
        if (recovery_path_since_ < 0.0 || recovery_jump)
            recovery_path_since_ = in.now_s;
        previous_path_cte_ = in.path_cte_m;
        previous_path_epsi_ = in.path_epsi_rad;
    }
    const bool recovery_path_ready = recovery_sample
        && in.now_s - recovery_path_since_ >= cfg_.stable_s;
    const char* recovery_issue = !in.path_valid ? "path_invalid"
        : !in.recovery_path_valid ? "fit_weak"
        : !recovery_sample ? "filter_disagreement"
        : recovery_jump ? "frame_jump" : "ok";
    const bool recovery_untrusted = !recovery_sample || recovery_jump;
    bool recovery_hold = false;
    if (mode_ == Mode::Recovering) {
        if (recovery_untrusted) {
            if (recovery_untrusted_since_ < 0.0) recovery_untrusted_since_ = in.now_s;
            recovery_hold = last_trusted_recovery_path_ >= 0.0
                && in.now_s - last_trusted_recovery_path_ <= cfg_.recovery_path_grace_s
                && in.now_s - recovery_untrusted_since_ <= cfg_.recovery_path_grace_s;
        } else {
            last_trusted_recovery_path_ = in.now_s;
            if (recovery_path_ready) recovery_untrusted_since_ = -1.0;
            // Hysteresis prevents 0.25/0.4 m/s target chatter around a single
            // threshold. The lower cap releases only inside the warning band.
            if (cte > cfg_.stop_cte_m || epsi > cfg_.stop_epsi_rad) recovery_large_error_ = true;
            else if (cte < cfg_.warn_cte_m && epsi < cfg_.warn_epsi_rad) recovery_large_error_ = false;
        }
    }
    const char* hazard = nullptr;
    if (!finite) hazard = "invalid_estimate";
    else if (!in.telemetry_valid || !std::isfinite(in.telemetry_age_s)
             || in.telemetry_age_s > cfg_.telemetry_timeout_s) hazard = "telemetry_stale";
    else if (!in.reference_aligned) hazard = "pose_unaligned";
    else if (front_blocked) hazard = "front_blocked";
    else if (!std::isfinite(in.pitch_rad) || !std::isfinite(in.roll_rad)
             || std::abs(in.pitch_rad) > 0.35 || std::abs(in.roll_rad) > 0.35)
        hazard = "pose_unsafe";
    else if (in.collision_age_s >= 0.0 && in.collision_age_s < cfg_.collision_cooldown_s)
        hazard = "collision_cooldown";
    else if (!in.path_valid && !short_loss) hazard = "path_invalid";
    else if (retained && (cte > cfg_.stop_cte_m || epsi > cfg_.stop_epsi_rad))
        // No fresh lane measurement exists while retained; at least stop if the
        // truck stops tracking the retained reference itself.
        hazard = "retained_path_error";
    else if (mode_ == Mode::Recovering && recovery_untrusted && !recovery_hold)
        hazard = "recovery_path_unstable";
    else if (in.path_valid && in.lane_error_trusted
             && (cte > cfg_.recovery_cte_m || epsi > cfg_.recovery_epsi_rad))
        hazard = "outside_recovery_envelope";

    if (hazard) {
        stop(hazard, in.now_s);
        path_retained_extended_ = false;
    }
    else if (mode_ == Mode::Recovering
             && (session_distance_ >= cfg_.recovery_total_distance_m
                 || in.now_s - session_start_ > cfg_.recovery_total_timeout_s)) {
        recovery_failed_ = true;
        stop("recovery_total_limit", in.now_s);
    } else if (short_loss || recovery_hold) {
        path_hold_ = true;
        if (mode_ != Mode::Recovering) mode_ = Mode::Limited;
        reason_ = recovery_hold ? "recovery_path_hold"
            : path_retained_extended_ ? "path_retained" : "path_hold";
        stable_since_ = -1.0;
    }
    else if (mode_ == Mode::Stopped) {
        // A clear, fresh path must remain available while actually stationary.
        // Severe-but-recoverable lane error is deliberately allowed here:
        // waiting for that error to disappear at rest would deadlock again.
        const bool ready = recovery_path_ready && speed < 0.15
            && gap >= cfg_.restart_clearance_m
            && in.now_s - since_ >= cfg_.stop_hold_s;
        if (stable(ready, in.now_s) && (!recovery_failed_ || recovered)) {
            mode_ = Mode::Recovering;
            reason_ = "clear_to_recover";
            recovery_start_ = last_progress_ = in.now_s;
            recovery_untrusted_since_ = -1.0;
            last_trusted_recovery_path_ = in.now_s;
            recovery_large_error_ = cte > cfg_.stop_cte_m || epsi > cfg_.stop_epsi_rad;
            if (session_start_ < 0.0 || recovered) {
                session_start_ = in.now_s;
                session_distance_ = 0.0;
            }
            best_cte_ = cte;
            best_epsi_ = epsi;
            best_preview_ = preview_error;
            stable_since_ = -1.0;
            recovery_failed_ = false;
        }
        else if (!recovery_path_ready) reason_ = "waiting_stable_path";
    } else if (mode_ == Mode::Recovering) {
        if (std::string_view(reason_) == "path_hold" || std::string_view(reason_) == "recovery_path_hold"
            || std::string_view(reason_) == "path_retained")
            reason_ = "recovering_path";
        // Initial turn-in can increase heading error while reducing the future
        // lateral error. Accept progress in any independent tracking measure.
        if (cte < best_cte_ - 0.03 || epsi < best_epsi_ - 0.02
            || preview_error < best_preview_ - 0.05) {
            last_progress_ = in.now_s;
            best_cte_ = std::min(best_cte_, cte);
            best_epsi_ = std::min(best_epsi_, epsi);
            best_preview_ = std::min(best_preview_, preview_error);
        }
        const bool aligned = stable(recovered || (!in.lane_error_trusted && recovery_path_ready), in.now_s);
        if (aligned && in.now_s - recovery_start_ >= cfg_.presteer_s + cfg_.stable_s) {
            mode_ = Mode::Limited;
            reason_ = "recovered";
            stable_since_ = -1.0;
            session_start_ = -1.0;
        } else if (!recovered && in.now_s - std::max(last_progress_,
                           recovery_start_ + cfg_.presteer_s) > cfg_.progress_timeout_s) {
            recovery_failed_ = true;
            stop("recovery_no_progress", in.now_s);
        }
    } else if (in.lane_error_trusted && (cte >= cfg_.stop_cte_m || epsi >= cfg_.stop_epsi_rad)) {
        stop("lane_stop", in.now_s);
    } else if (!in.lane_error_trusted) {
        mode_ = Mode::Limited;
        reason_ = "nearfield_uncertain";
        stable_since_ = -1.0;
    } else if (cte >= cfg_.warn_cte_m || epsi >= cfg_.warn_epsi_rad) {
        mode_ = Mode::Limited;
        reason_ = "lane_warning";
        stable_since_ = -1.0;
    } else if (path_loss_since_ >= 0.0) {
        mode_ = Mode::Limited;
        reason_ = "path_reacquiring";
        stable_since_ = -1.0;
    } else if (mode_ == Mode::Limited && stable(recovered, in.now_s)) {
        mode_ = Mode::Normal;
        reason_ = "tracking_ok";
        stable_since_ = -1.0;
    }
    double cap = mode_ == Mode::Normal ? std::numeric_limits<double>::infinity()
        : mode_ == Mode::Limited ? limited_cap(in)
        : mode_ == Mode::Recovering ? recovery_speed(in) : 0.0;
    limited_cap_now_ = mode_ == Mode::Limited ? cap : 0.0;
    double approach_cap=std::numeric_limits<double>::infinity();
    if(std::isfinite(gap) && gap>=0.) {
        // Start slowing before the hard stop envelope. Previously the normal
        // planner ignored the ray distance until it triggered a full stop.
        const double usable=std::max(0.,gap-cfg_.front_margin_m-cfg_.restart_clearance_m);
        const double capability=cfg_.capability_mps2();
        const double bt=capability*(cfg_.reaction_s+cfg_.approach_buffer_s);
        approach_cap=2*capability*usable
            /(std::sqrt(bt*bt+2*capability*usable)+bt);
    }
    if (path_hold_) {
        if (mode_ == Mode::Recovering && in.path_valid) {
            // A low-speed fit disagreement freezes the wheel target without
            // commanding a new launch or an artificial zero-speed target.
            cap = std::min(cap, speed);
        } else {
            // Inside an extended retention the cap stays at the crawl speed
            // instead of decaying to a stop; the bounds above end it.
            const double hold_cap = path_retained_extended_
                ? std::min(path_hold_speed_, cfg_.path_retain_speed_mps)
                : std::max(0.0, path_hold_speed_
                    - cfg_.path_hold_decel_mps2 * (in.now_s - path_loss_since_));
            if (path_retained_extended_)
                retained_target_speed_ = mode_ == Mode::Recovering ? std::min(cap, hold_cap) : hold_cap;
            cap = mode_ == Mode::Recovering ? std::min(cap, hold_cap) : hold_cap;
        }
    }
    cap=std::min(cap,approach_cap);
    return {mode_, reason_, cap, path_hold_, path_age, recovery_issue,
        recovery_untrusted_since_ < 0.0 ? 0.0 : std::max(0.0, in.now_s - recovery_untrusted_since_),
        path_retained_extended_};
}

void TruckSafety::apply(Plan& plan, const Input& in, double wheelbase_m)
{
    if (!cfg_.enabled) return;
    if (plan.steering.size() < 2) plan.steering.resize(2, 0.0);
    if (mode_ == Mode::Stopped || path_hold_) {
        // Keep the last bounded wheel target through a braking maneuver;
        // straightening here can drive a truck out of a bend before it stops.
        // A fresh, stable path chooses the new angle during recovery presteer.
        plan.acceleration = mode_ == Mode::Stopped ? -cfg_.brake_mps2
            : mode_ == Mode::Recovering && in.path_valid ? 0.0
            : path_retained_extended_
                ? std::clamp(0.5 * (retained_target_speed_ - in.speed_mps),
                             -cfg_.brake_mps2, cfg_.recovery_accel_mps2)
                : -cfg_.path_hold_decel_mps2;
        const double held_steer = path_hold_ && in.path_steering_valid
            ? in.path_steering_rad : last_steering_rad_;
        std::fill(plan.steering.begin(), plan.steering.end(), held_steer);
    } else if (mode_ == Mode::Recovering) {
        // A bounded low-speed feedback law also works at standstill. It does
        // not remove the ordinary MPC's low-speed guard for other profiles.
        const double delta = in.path_steering_valid ? in.path_steering_rad
            : std::atan(wheelbase_m * in.curvature) - in.epsi_rad
                - std::atan(0.15 * in.cte_m / (std::abs(in.speed_mps) + 0.5));
        std::fill(plan.steering.begin(), plan.steering.end(), delta);
        plan.acceleration = in.now_s - recovery_start_ < cfg_.presteer_s
            ? -cfg_.brake_mps2
            : std::clamp(recovery_speed(in) - in.speed_mps,
                         -cfg_.brake_mps2, cfg_.recovery_accel_mps2);
    } else if (mode_ == Mode::Limited) {
        // LIMITED is a warning state, not an emergency: with limited_decel_mps2 set, slowing down towards
        // limited_speed_mps is bounded by it instead of the full command (pedal 1.0 in the Bridge).
        const double strongest = cfg_.limited_decel_mps2 > 0.0 ? cfg_.limited_decel_mps2 : cfg_.brake_mps2;
        const double limited_target = limited_cap_now_ > 0.0 ? limited_cap_now_ : cfg_.limited_speed_mps;
        plan.acceleration = std::min(plan.acceleration,
            std::clamp(0.5 * (limited_target - in.speed_mps),
                       -strongest, cfg_.recovery_accel_mps2));
    }
    for (auto& delta : plan.steering)
        delta = std::clamp(delta, -cfg_.steering_limit_rad, cfg_.steering_limit_rad);
    last_steering_rad_ = plan.steering.front();
}

#include <planning/truck_safety.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using Mode = TruckSafety::Mode;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

struct Scenario {
    TruckSafetyConfig config;
    TruckSafety safety;
    TruckSafety::Input input;
    TruckSafety::Decision decision{Mode::Stopped, "startup", 0};
    bool raw_follows_tracker = true;
    static TruckSafetyConfig enabled_config() { TruckSafetyConfig c; c.enabled = true; return c; }
    explicit Scenario(TruckSafetyConfig c = enabled_config()) : config(c), safety(config)
    {
        input.path_valid = input.telemetry_valid = true;
        input.recovery_path_valid = true;
        input.telemetry_age_s = 0.0;
        input.clearance_m = 12.0;
    }
    void tick(double seconds = 0.1) {
        input.now_s += seconds;
        if (raw_follows_tracker) {
            input.path_cte_m = input.cte_m;
            input.path_epsi_rad = input.epsi_rad;
        }
        decision = safety.update(input);
    }
    void run(double seconds) { for (int i = 0; i < int(std::ceil(seconds / 0.1)); ++i) tick(); }
    void recovering() {
        for (int i = 0; i < 50 && decision.mode != Mode::Recovering; ++i) tick();
        check(decision.mode == Mode::Recovering, "Recovery state missing");
    }
    void normal() {
        for (int i = 0; i < 100 && decision.mode != Mode::Normal; ++i) tick();
        check(decision.mode == Mode::Normal, "Startup did not recover to normal");
    }
    Plan command() {
        Plan plan{1.5, {0.03, 0.03}, {}};
        safety.apply(plan, input, 5.8);
        return plan;
    }
};

int main()
{
    try {
        {
            // Reproduce startup before telemetry discovery: the old app used
            // host uptime, then switched to the much smaller CARLA clock.
            Scenario s;
            s.input.now_s = 780800.827;
            s.input.path_valid = s.input.telemetry_valid = false;
            s.tick();
            s.input.now_s = 43.716;
            s.input.path_valid = s.input.telemetry_valid = true;
            s.tick();
            s.run(0.8);
            check(s.decision.mode == Mode::Stopped && s.command().acceleration < 0,
                  "Clock rollback bypassed the stationary restart confirmation");
            s.normal();
            check(s.command().acceleration > 0,
                  "Startup clock rollback permanently blocked acceleration");
            // A new simulation episode must also stop and re-establish the
            // confirmation windows before allowing motion again.
            s.input.now_s = 1.0;
            s.tick();
            check(s.decision.mode == Mode::Stopped && s.command().acceleration < 0,
                  "New simulation clock retained a previous driving state");
            s.normal();
        }
        {
            Scenario s;
            s.input.reference_aligned = false;
            s.run(2.0);
            check(s.decision.mode == Mode::Stopped && std::string(s.decision.reason) == "pose_unaligned",
                  "Missing image pose must stop with an explicit alignment reason");
        }
        {
            Scenario s;
            s.input.telemetry_valid = false;
            s.run(5.0);
            check(s.decision.mode == Mode::Stopped, "Missing telemetry allowed motion");
            check(s.command().acceleration < 0, "Missing telemetry did not brake");
        }
        {
            Scenario s; s.normal();
            s.input.speed_mps = 2.0; s.input.cte_m = 0.9; s.tick();
            check(s.decision.mode == Mode::Limited, "Warning error should limit, not stop");
            check(s.command().acceleration < 0, "Limited state did not reduce excessive speed");
            s.input.cte_m = 0.0; s.run(0.5);
            check(s.decision.mode == Mode::Limited, "Recovery hysteresis missing");
            s.run(1.0); check(s.decision.mode == Mode::Normal, "Limited state did not release");
        }
        {
            Scenario s; s.normal();
            s.input.cte_m = 1.5; s.input.epsi_rad = 0.4; s.tick();
            check(s.decision.mode == Mode::Stopped, "Severe error did not stop");
            s.recovering(); s.run(s.config.presteer_s + 0.1);
            check(s.decision.mode == Mode::Recovering, "Unchanged lane error deadlocked recovery");
            const auto p = s.command();
            check(p.acceleration > 0 && p.steering[1] < 0,
                  "Recovery cannot start or steer toward path at zero speed");
            s.input.speed_mps = 0.35;
            for (int i = 0; i < 30; ++i) {
                s.input.cte_m = std::max(0.1, s.input.cte_m - 0.05);
                s.input.epsi_rad = std::max(0.02, s.input.epsi_rad - 0.015);
                s.tick();
            }
            s.run(3.0);
            check(s.decision.mode == Mode::Normal, "Corrected recovery did not resume driving");
        }
        {
            Scenario s; s.input.cte_m = -1.0;
            s.recovering();
            check(s.decision.mode == Mode::Recovering, "Recovery state missing");
            const auto p = s.command();
            check(p.acceleration < 0 && p.steering[1] > 0,
                  "Presteering must hold brake and prepare the correct wheel angle");
            s.run(s.config.presteer_s + 0.1);
            check(s.command().acceleration > 0, "Presteering never released brake");
        }
        {
            Scenario s; s.normal(); s.input.clearance_m = 0.5; s.tick();
            check(s.decision.mode == Mode::Stopped, "Front obstacle did not stop");
            s.input.clearance_m = 2.0; s.run(5.0);
            check(s.decision.mode == Mode::Stopped, "Insufficient restart clearance allowed motion");
            s.input.clearance_m = 12.0; s.run(2.0);
            check(s.decision.mode == Mode::Recovering, "Removed obstacle did not permit recovery");
        }
        {
            Scenario s; s.normal(); s.input.collision_age_s = 0; s.tick();
            s.run(3.0);
            check(s.decision.mode == Mode::Stopped, "Recent collision was ignored");
            s.input.collision_age_s = 3.0; s.run(1.5);
            check(s.decision.mode == Mode::Recovering, "Rear impact became a permanent stop");
            s.input.collision_age_s = 0.0; s.tick();
            check(s.decision.mode == Mode::Stopped, "Impact during recovery did not stop");
        }
        {
            Scenario s; s.normal(); s.input.path_valid = false; s.run(3.0);
            check(s.decision.mode == Mode::Stopped, "Stale tracking values bypassed invalid path");
            s.input.path_valid = true; s.run(2.5);
            check(s.decision.mode == Mode::Recovering, "Reacquired path did not recover");
            s.input.telemetry_age_s = 2.0; s.tick();
            check(s.decision.mode == Mode::Stopped, "Stale telemetry allowed recovery");
        }
        {
            Scenario s; s.normal(); s.input.roll_rad = 0.5; s.run(4.0);
            check(s.decision.mode == Mode::Stopped, "Unsafe pose allowed motion");
            s.input.roll_rad = 0.0; s.input.epsi_rad = 0.6; s.run(4.0);
            check(s.decision.mode == Mode::Stopped, "Unrecoverable heading allowed motion");
        }
        {
            Scenario s; s.input.cte_m = 1.0; s.run(15.0);
            check(s.decision.mode == Mode::Stopped, "No-progress recovery never stopped");
            s.run(10.0);
            check(s.decision.mode == Mode::Stopped, "Failed recovery retried blindly");
            s.input.cte_m = 0; s.run(6.0);
            check(s.decision.mode == Mode::Normal, "Actual realignment could not clear recovery hold");
        }
        {
            Scenario s; s.input.cte_m = 1.0; s.run(2.8);
            for (int i = 0; i < 60 && s.decision.mode == Mode::Recovering; ++i) {
                s.input.speed_mps = 0.4;
                s.input.cte_m -= 0.005;
                s.tick();
            }
            check(s.decision.mode == Mode::Recovering && s.decision.speed_cap_mps > 0,
                  "Continuous improving recovery stopped at the old 2m boundary");
        }
        {
            Scenario s; s.normal(); s.input.speed_mps = 3.0; s.input.clearance_m = 4.0; s.tick();
            check(s.decision.mode == Mode::Stopped, "Speed-dependent stopping distance missing");
        }
        {
            TruckSafetyConfig c; TruckSafety disabled(c);
            TruckSafety::Input in; disabled.update(in);
            Plan p{1.5, {0.3, 0.3}, {}}; disabled.apply(p, in, 5.8);
            check(p.acceleration == 1.5 && p.steering[1] == 0.3,
                  "Disabled supervisor changed passenger commands");
            c.enabled = true; c.resume_cte_m = c.warn_cte_m;
            bool rejected = false;
            try { TruckSafety invalid(c); } catch (const std::invalid_argument&) { rejected = true; }
            check(rejected, "Inconsistent thresholds accepted");
        }
        {
            Scenario s; s.input.cte_m = 1.0;
            bool realigned = false;
            for (int i = 0; i < 1000; ++i) {
                s.tick();
                const auto p = s.command();
                s.input.speed_mps = std::max(0.0, s.input.speed_mps + p.acceleration * 0.1);
                s.input.cte_m += s.input.speed_mps * std::sin(s.input.epsi_rad) * 0.1;
                s.input.epsi_rad += s.input.speed_mps * std::tan(p.steering[1]) / 5.8 * 0.1;
                if (s.decision.mode == Mode::Limited && std::string(s.decision.reason) == "recovered") {
                    realigned = true; break;
                }
            }
            check(realigned, "Bicycle-model truck did not realign using continuous crawl recovery");
        }
        {
            Scenario s; s.input.clearance_m=60.; s.normal(); s.input.speed_mps = 3.0;
            Plan turn{0.2, {-0.04, -0.04}, {}};
            s.safety.apply(turn, s.input, 5.8);
            s.input.path_valid = false; s.run(0.3);
            const auto held = s.command();
            check(s.decision.mode == Mode::Limited && s.decision.path_held,
                  "A brief path loss immediately requested a full stop");
            check(s.decision.speed_cap_mps > 2.5 && held.acceleration == -0.5,
                  "Brief path loss did not decelerate gently from the current speed");
            check(held.steering[1] == -0.04, "Brief path loss straightened the truck");
            s.input.path_valid = true; s.run(2.5);
            check(s.decision.mode == Mode::Normal, "Stable reacquisition could not restore normal tracking");
        }
        {
            Scenario s; s.normal(); s.input.speed_mps = 2.5;
            Plan turn{0.1, {0.08, 0.08}, {}}; s.safety.apply(turn, s.input, 5.8);
            s.input.path_valid = false; s.run(1.2);
            const auto braking = s.command();
            check(s.decision.mode == Mode::Stopped && s.decision.speed_cap_mps == 0,
                  "Sustained loss kept driving on a stale path");
            check(braking.acceleration == -2.0 && braking.steering[1] == 0.08,
                  "Full braking erased the last usable turn");
            s.input.path_valid = true; s.run(3.0);
            check(s.decision.mode == Mode::Stopped, "Reacquisition bypassed actual standstill");
            s.input.speed_mps = 0; s.run(2.0);
            check(s.decision.mode == Mode::Recovering, "Sustained path loss became a permanent stop");
        }
        {
            Scenario s; s.normal(); s.input.speed_mps = 2;
            for (int i = 0; i < 10 && s.decision.mode != Mode::Stopped; ++i) {
                s.input.path_valid = i % 2 != 0;
                s.tick(0.2);
            }
            check(s.decision.mode == Mode::Stopped, "Flapping path renewed its grace indefinitely");
        }
        {
            Scenario s; s.input.path_valid = false; s.run(5.0);
            check(s.decision.mode == Mode::Stopped && !s.decision.path_held,
                  "Startup without any valid path allowed blind motion");
        }
        {
            Scenario s; s.normal(); s.input.cte_m = 0.9; s.input.speed_mps = 2;
            s.tick(); s.command(); s.input.path_valid = false; s.tick();
            check(s.decision.speed_cap_mps <= 1.0, "Path hold raised an existing limited speed cap");
        }
        for (int hazard = 0; hazard < 4; ++hazard) {
            Scenario s; s.normal(); s.input.speed_mps = 2; s.command();
            s.input.path_valid = false; s.tick();
            if (hazard == 0) s.input.clearance_m = 0.0;
            if (hazard == 1) s.input.telemetry_age_s = 2.0;
            if (hazard == 2) s.input.collision_age_s = 0.0;
            if (hazard == 3) s.input.roll_rad = 0.4;
            s.tick();
            check(s.decision.mode == Mode::Stopped && !s.decision.path_held
                      && s.command().acceleration == -2.0,
                  "Path-loss grace bypassed an immediate physical hazard");
        }
        {
            Scenario s; s.input.cte_m = 2.6; s.input.epsi_rad = -0.155;
            s.recovering();
            check(s.decision.speed_cap_mps == 0.25, "Large-error recovery did not use the lower crawl cap");
            s.run(s.config.presteer_s + 0.1);
            const auto crawl = s.command();
            check(crawl.acceleration > 0 && crawl.steering[1] < 0,
                  "A stable 2.6m path remained locked out by the old recovery envelope");
        }
        {
            Scenario s; s.input.cte_m = 2.6; s.input.recovery_path_valid = false;
            s.run(6.0);
            check(s.decision.mode == Mode::Stopped, "Weak path authorized large-error recovery");
            s.input.recovery_path_valid = true; s.run(2.5);
            check(s.decision.mode == Mode::Recovering, "Strong stable path could not release recovery");
        }
        {
            Scenario s; s.input.cte_m = 2.6; s.raw_follows_tracker = false;
            for (int i = 0; i < 60; ++i) {
                s.input.path_cte_m = i % 2 ? 2.4 : 2.8;
                s.tick();
            }
            check(s.decision.mode == Mode::Stopped, "Jumpy path authorized recovery");
            s.input.path_cte_m = 2.6; s.run(2.5);
            check(s.decision.mode == Mode::Recovering, "Stabilized raw path remained locked out");
        }
        {
            Scenario s; s.input.cte_m = 2.9; s.run(6.0);
            check(s.decision.mode == Mode::Stopped, "Recovery drove beyond its enlarged bounded envelope");
        }
        {
            Scenario s; s.input.cte_m = 2.6; s.recovering(); s.command();
            s.input.recovery_path_valid = false; s.tick();
            check(s.decision.mode == Mode::Recovering && s.decision.path_held,
                  "One weak recovery fit immediately requested a full stop");
            s.run(1.0);
            check(s.decision.mode == Mode::Stopped && s.decision.speed_cap_mps == 0,
                  "Sustained weak recovery fit kept driving");
        }
        {
            Scenario s; s.input.cte_m = 1.0; s.recovering(); s.command();
            s.run(s.config.presteer_s + 0.1);
            for (int i = 0; i < 45; ++i) {
                s.input.speed_mps = 0.4; s.input.cte_m -= 0.004; s.tick(); s.command();
            }
            s.input.path_valid = false; s.run(0.6);
            check(s.decision.mode == Mode::Recovering && s.decision.path_held,
                  "A recovery path dropout stopped at the removed crawl boundary");
            s.run(0.5);
            check(s.decision.mode == Mode::Stopped
                      && std::string(s.decision.reason) == "path_invalid",
                  "Continuous recovery bypassed a sustained path loss");
        }
        for (double initial_cte : {-2.6, 2.6}) {
            Scenario s; s.input.cte_m = initial_cte;
            bool realigned = false;
            double wheel_angle = 0.0;
            for (int i = 0; i < 1800; ++i) {
                s.tick();
                const auto p = s.command();
                wheel_angle += std::clamp(p.steering[1] - wheel_angle, -0.018, 0.018);
                s.input.speed_mps = std::max(0.0, std::min(s.decision.speed_cap_mps,
                    s.input.speed_mps + std::clamp(p.acceleration, -2.0, 0.3) * 0.1));
                s.input.cte_m += s.input.speed_mps * std::sin(s.input.epsi_rad) * 0.1;
                s.input.epsi_rad += s.input.speed_mps * std::tan(wheel_angle) / 5.8 * 0.1;
                if (s.decision.mode == Mode::Limited && std::string(s.decision.reason) == "recovered") {
                    realigned = true; break;
                }
            }
            check(realigned, "Large-error truck failed bounded continuous kinematic recovery");
            std::cout << "Recovered " << initial_cte << "m offset in " << s.input.now_s << "s\n";
        }
        {
            Scenario s; s.input.cte_m = 2.6; s.recovering();
            for (int i = 0; i < 250; ++i) {
                s.input.speed_mps = 0.25; s.input.cte_m -= 0.002; s.tick(); s.command();
                check(s.decision.mode == Mode::Recovering,
                      "Improving recovery stopped at an old distance or 20s segment limit");
            }
        }
        {
            Scenario s; s.input.cte_m = 1; s.recovering(); s.run(1.3);
            s.input.speed_mps = 0.35;
            const double wheel = s.command().steering[1];
            s.input.recovery_path_valid = false; s.tick();
            check(s.decision.path_held && std::string(s.decision.recovery_path_issue) == "fit_weak"
                      && s.decision.speed_cap_mps > 0,
                  "Brief quality loss zeroed the speed or hid its reason");
            const auto held = s.command();
            check(held.acceleration == 0 && held.steering[1] == wheel,
                  "Brief quality loss changed steering or requested a new launch/brake");
            s.input.recovery_path_valid = true; s.tick();
            check(s.decision.mode == Mode::Recovering && !s.decision.path_held
                      && s.command().acceleration > 0,
                  "Good fit restarted presteer instead of continuing recovery");
        }
        {
            Scenario s; s.input.cte_m = 1; s.recovering(); s.input.speed_mps = .35;
            for (int i=0; i<14 && s.decision.mode==Mode::Recovering; ++i) {
                s.input.recovery_path_valid = i%2 == 1; s.tick();
            }
            check(s.decision.mode == Mode::Stopped,
                  "Intermittent good fits renewed recovery quality grace indefinitely");
        }
        {
            Scenario s; s.input.cte_m = 1; s.recovering(); s.input.speed_mps = .35;
            s.input.recovery_path_valid = false; s.tick();
            s.input.clearance_m = 0; s.tick();
            check(s.decision.mode == Mode::Stopped && s.command().acceleration == -2,
                  "Recovery quality grace bypassed a real obstacle");
        }
        {
            auto cfg = Scenario::enabled_config(); cfg.recovery_total_distance_m = 2;
            Scenario s(cfg); s.input.cte_m = 2; s.recovering();
            for (int i=0; i<100 && s.decision.mode==Mode::Recovering; ++i) {
                s.input.speed_mps=.4; s.input.cte_m-=.004; s.tick();
            }
            check(s.decision.mode==Mode::Stopped
                      && std::string(s.decision.reason)=="recovery_total_limit",
                  "Continuous recovery bypassed total distance budget");
        }
        {
            auto cfg = Scenario::enabled_config(); cfg.recovery_total_timeout_s=5;
            cfg.progress_timeout_s=100;
            Scenario s(cfg); s.input.cte_m=1; s.recovering(); s.run(6);
            check(s.decision.mode==Mode::Stopped
                      && std::string(s.decision.reason)=="recovery_total_limit",
                  "Continuous recovery bypassed total time budget");
        }
        {
            Scenario s; s.input.cte_m=1.5; s.recovering();
            s.input.cte_m=1.39; s.tick();
            check(s.decision.speed_cap_mps==.25, "Crawl cap chattered at the stop threshold");
            for(int i=0;i<12;++i) {s.input.cte_m-=.055; s.tick();}
            check(s.decision.mode==Mode::Recovering && s.decision.speed_cap_mps==.4,
                  "Large-error speed hysteresis never released inside the warning band");
        }
        {
            TruckSafetyConfig c=Scenario::enabled_config();c.reaction_s=2.5;
            Scenario s(c);s.input.clearance_m=60.;s.normal();
            s.input.speed_mps=8.;s.tick();
            check(s.decision.mode==Mode::Normal&&s.decision.speed_cap_mps>8.,"Clear 60m road cannot allow 8m/s");
            s.input.clearance_m=45.;s.tick();
            check(s.decision.mode==Mode::Normal&&s.decision.speed_cap_mps>0&&s.decision.speed_cap_mps<8.,
                  "Ray obstacle does not slow before the emergency envelope");
            s.input.clearance_m=20.;s.tick();
            check(s.decision.mode==Mode::Stopped&&s.decision.speed_cap_mps==0.,"Approach cap bypassed real emergency stop");
        }
        {
            TruckSafetyConfig c=Scenario::enabled_config();c.reaction_s=2.5;
            Scenario s(c);s.input.clearance_m=60.;s.normal();s.input.speed_mps=7.9;
            s.input.has_cipo=true;s.input.cipo_distance_m=21.5;s.tick();
            check(s.decision.mode==Mode::Normal&&s.decision.speed_cap_mps<7.9,
                  "One-frame camera flicker latched a full stop or did not slow");
            s.input.has_cipo=false;s.tick();
            check(s.decision.mode==Mode::Normal,"Cleared camera flicker required a full stop");
            s.input.has_cipo=true;s.run(.5);
            check(s.decision.mode==Mode::Stopped,"Persistent camera obstacle was ignored");
            Scenario urgent(c);urgent.input.clearance_m=60.;urgent.normal();urgent.input.speed_mps=7.9;
            urgent.input.has_cipo=true;urgent.input.cipo_distance_m=5.;urgent.tick();
            check(urgent.decision.mode==Mode::Stopped,"Close camera target was delayed by confirmation");
        }
        {
            // Path retention (bend-entrance window collapse). Disabled by default.
            TruckSafetyConfig base = Scenario::enabled_config();
            base.path_loss_grace_s = 1.2;
            {
                Scenario s(base); s.normal(); s.input.speed_mps = 1.9; s.tick();
                s.input.path_valid = false; s.input.path_retained = true; s.run(2.0);
                check(s.decision.mode == Mode::Stopped && std::string(s.decision.reason) == "path_invalid",
                      "Retention flag changed behaviour while path_retain_s is 0");
            }
            TruckSafetyConfig keep = base;
            keep.path_retain_s = 10.0; keep.path_retain_distance_m = 12.0; keep.path_retain_speed_mps = 0.8;
            {
                Scenario s(keep); s.normal(); s.input.speed_mps = 1.9; s.tick();
                s.input.path_valid = false; s.input.path_retained = true; s.run(3.0);
                check(s.decision.mode == Mode::Limited && std::string(s.decision.reason) == "path_retained"
                      && s.decision.path_held && s.decision.path_retained,
                      "Retained path did not stay in a bounded hold after the ordinary grace");
                check(std::abs(s.decision.speed_cap_mps - 0.8) < 1e-9,
                      "Retained hold did not cap at the crawl speed");
                s.input.speed_mps = 0.8;
                const auto p = s.command();
                check(std::abs(p.acceleration) < 0.05, "Retained hold at crawl speed still accelerates or brakes");
                s.input.speed_mps = 1.9;
                check(s.command().acceleration < 0, "Retained hold above crawl speed did not slow");
            }
            {
                Scenario s(keep); s.normal(); s.input.speed_mps = 0.5; s.tick();
                s.input.path_valid = false; s.input.path_retained = true; s.run(9.0);
                check(s.decision.mode == Mode::Limited, "Retention ended before its time bound");
                s.run(2.5);
                check(s.decision.mode == Mode::Stopped && std::string(s.decision.reason) == "path_invalid",
                      "Retention ignored its time bound");
            }
            {
                Scenario s(keep); s.normal(); s.input.speed_mps = 2.0; s.tick();
                s.input.path_valid = false; s.input.path_retained = true; s.run(5.0);
                check(s.decision.mode == Mode::Limited, "Retention ended before its distance bound");
                s.run(3.0);
                check(s.decision.mode == Mode::Stopped, "Retention ignored its distance bound");
            }
            {
                Scenario s(keep); s.normal(); s.input.speed_mps = 1.0; s.tick();
                s.input.path_valid = false; s.input.path_retained = false; s.run(2.0);
                check(s.decision.mode == Mode::Stopped, "A non-retainable path loss was extended");
            }
            {
                Scenario s(keep); s.normal(); s.input.speed_mps = 1.0; s.tick();
                s.input.path_valid = false; s.input.path_retained = true; s.run(3.0);
                s.input.clearance_m = 0.5; s.tick();
                check(s.decision.mode == Mode::Stopped && std::string(s.decision.reason) == "front_blocked",
                      "Retention suppressed the front-obstacle stop");
            }
            {
                Scenario s(keep); s.normal(); s.input.speed_mps = 1.0; s.tick();
                s.input.path_valid = false; s.input.path_retained = true; s.run(3.0);
                s.input.path_valid = true; s.input.path_retained = false; s.run(3.0);
                check(s.decision.mode == Mode::Normal, "Returning path did not leave retention");
            }
            {
                Scenario s(keep);
                s.input.path_valid = false; s.input.path_retained = true; s.run(3.0);
                check(s.decision.mode == Mode::Stopped, "Retention started a vehicle that was already stopped");
            }
            {
                // Loss that begins at standstill must not accelerate the truck.
                Scenario s(keep); s.normal(); s.input.speed_mps = 0.0; s.tick();
                s.input.path_valid = false; s.input.path_retained = true; s.run(3.0);
                check(s.decision.mode == Mode::Limited && s.decision.speed_cap_mps == 0.0,
                      "Retention from standstill raised the speed cap");
                check(s.command().acceleration <= 1e-9, "Retention from standstill commanded acceleration");
            }
            {
                // A retained episode that ends with an accepted fit renews the grace.
                Scenario s(keep); s.normal(); s.input.speed_mps = 1.0; s.tick();
                s.input.path_valid = false; s.input.path_retained = true; s.run(3.0);
                s.input.path_valid = true; s.input.path_retained = false; s.run(0.2);
                s.input.path_valid = false; s.run(0.9);
                check(s.decision.mode != Mode::Stopped,
                      "A reject right after a retained episode ended stopped the truck without grace");
                s.run(1.0);
                check(s.decision.mode == Mode::Stopped, "Renewed grace was never exhausted");
            }
            {
                // Tracking error against the retained reference still stops the truck.
                Scenario s(keep); s.normal(); s.input.speed_mps = 1.0; s.tick();
                s.input.path_valid = false; s.input.path_retained = true; s.run(3.0);
                s.input.cte_m = 1.6; s.tick();
                check(s.decision.mode == Mode::Stopped && std::string(s.decision.reason) == "retained_path_error",
                      "Large tracking error during retention was ignored");
                check(!s.decision.path_retained, "Stopped decision still reports retention");
            }
            {
                // The distance budget restarts with each new loss episode.
                Scenario s(keep); s.normal(); s.input.speed_mps = 2.0; s.tick();
                s.input.path_valid = false; s.input.path_retained = true; s.run(4.0);
                check(s.decision.mode == Mode::Limited, "First episode ended early");
                s.input.path_valid = true; s.input.path_retained = false; s.run(3.0);
                s.input.path_valid = false; s.input.path_retained = true; s.run(4.0);
                check(s.decision.mode == Mode::Limited,
                      "Distance from an earlier loss episode was carried into a new one");
            }
            {
                check(retained_path_flag(true, true, false, true), "Retained flag lost");
                check(!retained_path_flag(false, true, false, true) && !retained_path_flag(true, false, false, true)
                      && !retained_path_flag(true, true, true, true) && !retained_path_flag(true, true, false, false),
                      "Retained flag ignored a gating condition");
                check(path_steering_age_limit_s(true, 10.0) == 10.0 && path_steering_age_limit_s(true, 0.5) == 1.2
                      && path_steering_age_limit_s(false, 10.0) == 1.2, "Steering age limit wrong");
            }
            for (int bad = 0; bad < 3; ++bad) {
                TruckSafetyConfig c = keep;
                if (bad == 0) c.path_retain_s = 1.0;                   // not longer than the grace
                if (bad == 1) c.path_retain_speed_mps = 1.5;           // above the limited speed
                if (bad == 2) c.path_retain_distance_m = 0.0;
                bool rejected = false;
                try { TruckSafety unused(c); } catch (const std::exception&) { rejected = true; }
                check(rejected, "Inconsistent path retention limits were accepted");
            }
        }
        {
            // Brake capability is separate from the commanded deceleration.
            TruckSafetyConfig c = Scenario::enabled_config();
            c.brake_mps2 = 2.0; c.brake_capability_mps2 = 6.0; c.reaction_s = 1.0; c.front_margin_m = 2.0;
            c.restart_clearance_m = 3.0; c.approach_buffer_s = 2.0;
            const auto threshold = [&](double v) { return 2.0 + v * 1.0 + v * v / 12.0; };
            for (double v : {8.0, 11.3, 16.0}) {
                Scenario clear(c); clear.input.clearance_m = 100.; clear.normal();
                clear.input.speed_mps = v; clear.input.clearance_m = threshold(v) + 1.0; clear.tick();
                check(clear.decision.mode == Mode::Normal, "Clearance above the capability-based threshold stopped the truck");
                Scenario hit(c); hit.input.clearance_m = 100.; hit.normal();
                hit.input.speed_mps = v; hit.input.clearance_m = threshold(v) - 1.0; hit.tick();
                check(hit.decision.mode == Mode::Stopped && std::string(hit.decision.reason) == "front_blocked",
                      "Clearance below the capability-based threshold did not stop the truck");
            }
            // The 2026-10-30 downhill false hits (55.1 m @ 11.3, 49.5 m @ 9.8, 53.8 m @ 12.3 m/s) are now clear.
            for (auto [v, clearance] : {std::pair{11.34, 55.14}, std::pair{9.81, 49.52}, std::pair{12.26, 53.83}}) {
                Scenario s(c); s.input.clearance_m = 100.; s.normal();
                s.input.speed_mps = v; s.input.clearance_m = clearance; s.tick();
                check(s.decision.mode == Mode::Normal, "Observed far hit still stops the truck");
            }
            // A clear 100 m ray range must allow 16 m/s (the old constants capped it near 12.6 m/s).
            Scenario fast(c); fast.input.clearance_m = 100.; fast.normal();
            fast.input.speed_mps = 14.; fast.tick();
            check(fast.decision.speed_cap_mps >= 16.0, "Approach cap on a clear 100 m road blocks 16 m/s");
            // Stopped mode still commands brake_mps2, not the capability value.
            Scenario stop(c); stop.input.clearance_m = 100.; stop.normal();
            stop.input.speed_mps = 8.; stop.input.clearance_m = 5.; stop.tick();
            check(stop.decision.mode == Mode::Stopped, "Close obstacle did not stop");
            check(std::abs(stop.command().acceleration - (-2.0)) < 1e-9, "Stopped mode commanded the capability, not brake_mps2");
            // Capability unset (0) reproduces the legacy formula exactly.
            TruckSafetyConfig legacy = Scenario::enabled_config(); legacy.reaction_s = 2.5;
            Scenario old(legacy); old.input.clearance_m = 100.; old.normal();
            old.input.speed_mps = 11.3; old.input.clearance_m = 1.0 + 11.3 * 2.5 + 11.3 * 11.3 / 4.0 - 0.5; old.tick();
            check(old.decision.mode == Mode::Stopped, "Legacy formula changed when capability is unset");
            bool rejected = false;
            TruckSafetyConfig bad = c; bad.brake_capability_mps2 = -1.0;
            try { TruckSafety unused(bad); } catch (const std::exception&) { rejected = true; }
            check(rejected, "Negative brake capability accepted");
        }
        {
            // LIMITED at speed: gradual deceleration instead of the full command.
            for (double v : {6.0, 13.0, 15.0}) {
                TruckSafetyConfig legacy = Scenario::enabled_config();
                Scenario old(legacy); old.input.clearance_m = 100.; old.normal();
                old.input.speed_mps = v; old.input.cte_m = 0.9; old.tick();
                check(old.decision.mode == Mode::Limited, "Warning error did not limit");
                check(std::abs(old.command().acceleration - (-2.0)) < 1e-9, "Legacy LIMITED command changed");
                TruckSafetyConfig soft = legacy; soft.limited_decel_mps2 = 0.8;
                Scenario s(soft); s.input.clearance_m = 100.; s.normal();
                s.input.speed_mps = v; s.input.cte_m = 0.9; s.tick();
                check(s.decision.mode == Mode::Limited, "Warning error did not limit (soft)");
                const double a = s.command().acceleration;
                check(std::abs(a - (-0.8)) < 1e-9, "LIMITED deceleration is not bounded by limited_decel_mps2");
                check(s.decision.speed_cap_mps == soft.limited_speed_mps, "LIMITED speed cap changed");
            }
            // Near the limited speed the proportional term is already gentler than the bound.
            TruckSafetyConfig soft = Scenario::enabled_config(); soft.limited_decel_mps2 = 0.8;
            Scenario near(soft); near.input.clearance_m = 100.; near.normal();
            near.input.speed_mps = 1.4; near.input.cte_m = 0.9; near.tick();
            check(std::abs(near.command().acceleration - (-0.2)) < 1e-9, "Proportional term lost near the limited speed");
            // Hazard stops are unaffected by the gradual setting.
            Scenario stop(soft); stop.input.clearance_m = 100.; stop.normal();
            stop.input.speed_mps = 13.; stop.input.cte_m = 1.5; stop.input.epsi_rad = 0.4; stop.tick();
            check(stop.decision.mode == Mode::Stopped, "Severe error did not stop");
            check(std::abs(stop.command().acceleration - (-2.0)) < 1e-9, "Stopped command softened");
            Scenario block(soft); block.input.clearance_m = 100.; block.normal();
            block.input.speed_mps = 13.; block.input.clearance_m = 5.; block.tick();
            check(block.decision.mode == Mode::Stopped && std::abs(block.command().acceleration - (-2.0)) < 1e-9,
                  "Front-blocked stop softened");
            for (double bad : {-0.1, 2.5}) {
                TruckSafetyConfig c = soft; c.limited_decel_mps2 = bad;
                bool rejected = false;
                try { TruckSafety unused(c); } catch (const std::exception&) { rejected = true; }
                check(rejected, "Invalid limited_decel_mps2 accepted");
            }
        }
        {
            // Graded LIMITED cap: 7 m/s at the warning line falling to 3 m/s at the stop line; thresholds unchanged.
            TruckSafetyConfig graded = Scenario::enabled_config();
            graded.brake_mps2 = 6.0; graded.limited_decel_mps2 = 2.4; graded.stop_epsi_rad = 0.50;
            graded.limited_warn_speed_mps = 7.0; graded.limited_stop_speed_mps = 3.0; graded.nearfield_speed_mps = 6.0;
            auto cap_at = [&](double cte, double epsi, double v) {
                Scenario s(graded); s.input.clearance_m = 100.; s.normal();
                s.input.speed_mps = v; s.input.cte_m = cte; s.input.epsi_rad = epsi; s.tick();
                return s;
            };
            { auto s = cap_at(0.85, 0.0, 11.0);
              check(s.decision.mode == Mode::Limited, "Graded: warning did not limit");
              check(std::abs(s.decision.speed_cap_mps - (7.0 - 4.0 * 0.05 / 0.6)) < 1e-9, "Graded: cap at cte 0.85");
              check(std::abs(s.command().acceleration - 0.5 * (s.decision.speed_cap_mps - 11.0)) < 1e-9,
                    "Graded: braking toward the cap"); }
            { auto s = cap_at(1.1, 0.0, 9.0);
              check(std::abs(s.decision.speed_cap_mps - 5.0) < 1e-9, "Graded: cap at cte midway");
              check(std::abs(s.command().acceleration - (-2.0)) < 1e-9, "Graded: proportional braking toward 5 m/s"); }
            { auto s = cap_at(0.5, 0.45, 9.0);   // epsi 0.45 is 0.833 of the way from 0.2 to 0.5
              check(s.decision.mode == Mode::Limited, "Graded: epsi warning did not limit");
              check(std::abs(s.decision.speed_cap_mps - (7.0 - 4.0 * (0.25 / 0.3))) < 1e-9, "Graded: epsi drives the cap"); }
            { auto s = cap_at(1.39, 0.0, 6.0);
              check(s.decision.mode == Mode::Limited && s.decision.speed_cap_mps < 3.1 && s.decision.speed_cap_mps >= 3.0,
                    "Graded: cap reaches the stop-line value"); }
            { auto s = cap_at(1.45, 0.0, 9.0);
              check(s.decision.mode == Mode::Stopped && s.decision.speed_cap_mps == 0.0, "Graded: stop line unchanged"); }
            { TruckSafetyConfig legacy = Scenario::enabled_config();
              Scenario s(legacy); s.input.clearance_m = 100.; s.normal();
              s.input.speed_mps = 9.; s.input.cte_m = 1.1; s.tick();
              check(s.decision.speed_cap_mps == legacy.limited_speed_mps, "Graded off: legacy cap changed"); }
            { Scenario s(graded); s.input.clearance_m = 100.; s.normal();
              s.input.speed_mps = 9.; s.input.lane_error_trusted = false; s.tick();
              check(s.decision.mode == Mode::Limited, "Nearfield: untrusted lane error did not limit");
              check(std::string(s.decision.reason) == "nearfield_uncertain" && s.decision.speed_cap_mps == 6.0,
                    "Nearfield: cap not 6 m/s"); }
            for (auto edit : {+[](TruckSafetyConfig& c) { c.limited_stop_speed_mps = 8.0; },
                              +[](TruckSafetyConfig& c) { c.limited_stop_speed_mps = 0.5; },
                              +[](TruckSafetyConfig& c) { c.nearfield_speed_mps = 0.5; },
                              +[](TruckSafetyConfig& c) { c.limited_warn_speed_mps = -1.0; }}) {
                TruckSafetyConfig c = graded; edit(c);
                bool rejected = false;
                try { TruckSafety unused(c); } catch (const std::exception&) { rejected = true; }
                check(rejected, "Invalid graded LIMITED speed accepted");
            }
        }
        std::cout << "Staged safety, path-loss and recovery scenarios passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}

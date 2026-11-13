// Synthetic replay of the 2026-10-30 bend-entrance event: the model's visible
// window collapses from about [7.7,20.5] m to [8.2,12.4] m and the path jumps
// ~3 m to the wrong side while the truck barely moves.
#include "retention_support.hpp"
#include <iostream>

using namespace retention_test;

namespace {
// Warm-up once per configuration and copy it, to keep the test fast.
const Rig& warmed(float ratio)
{
    static const Rig legacy = [] { Rig r(0.f); r.warm(7.7, 20.5, 40); return r; }();
    static const Rig guarded = [] { Rig r(0.5f); r.warm(7.7, 20.5, 40); return r; }();
    return ratio > 0.f ? guarded : legacy;
}
}  // namespace

int main()
{
    try {
        // 1. Guard off: the collapsed, shifted candidate is adopted after the short
        //    confirmation and the reference jumps (the incident behaviour).
        {
            Rig rig = warmed(0.f);
            const auto good = rig.step(7.7, 20.5, 0.0);
            require(good.path_valid && good.nearfield_trusted, "warm-up did not reach a trusted fit");
            bool accepted = false; int frames = 0;
            LateralFusionEstimate e;
            for (; frames < 6 && !accepted; ++frames) { e = rig.step(8.2, 12.4, 3.0, 1.0); accepted = e.path_valid; }
            require(accepted && frames <= 4, "legacy rule no longer adopts the candidate within ~0.8 s");
            require(std::abs(e.cte_m - good.cte_m) > 2.0, "legacy baseline did not reproduce the lateral jump");
            require(!e.path_retained, "retention reported while the guard is disabled");
            std::cout << "baseline: adopted after " << frames << " frames, cte " << good.cte_m << " -> " << e.cte_m << '\n';
        }
        // 2. Guard on: collapsed candidate is held out, the earlier reference stays
        //    available and flagged, then it is adopted only after ~3 s.
        {
            Rig rig = warmed(0.5f);
            const auto good = rig.step(7.7, 20.5, 0.0);
            require(good.path_valid && good.nearfield_trusted, "warm-up did not reach a trusted fit");
            int rejected = 0, adopted_at = -1;
            for (int k = 0; k < 40; ++k) {
                const auto e = rig.step(8.2, 12.4, 3.0, 1.0);
                if (e.path_valid) { adopted_at = k; break; }
                ++rejected;
                require(e.path_retained, "rejected collapsed frame was not flagged retainable");
                require(e.valid && e.reference.size() > 2, "retained reference missing");
                require(std::abs(local_y(e, 8.0) - world_path(8.0 + rig.px)) < 0.35,
                        "retained reference drifted from the earlier path");
            }
            require(adopted_at >= 14 && adopted_at <= 17,
                    "collapsed candidate adopted outside the 3 s window (frame " + std::to_string(adopted_at) + ")");
            std::cout << "guard: held " << rejected << " frames, adopted at frame " << adopted_at << '\n';
        }
        // 3. Guard on, but the model returns to the true path: accepted at once,
        //    no retention flag, history kept.
        {
            Rig rig = warmed(0.5f);
            const auto good = rig.step(7.7, 20.5, 0.0);
            for (int k = 0; k < 4; ++k) {
                const auto e = rig.step(8.2, 12.4, 3.0, 1.0);
                require(!e.path_valid && e.path_retained, "collapsed candidate not held");
            }
            const auto back = rig.step(7.7, 20.5, 0.0, 1.0);
            require(back.path_valid && !back.path_retained, "true path was not accepted after the model recovered");
            require(back.history_used, "history was discarded although the true path returned");
            require(std::abs(back.cte_m - good.cte_m) < 0.5, "recovered cte differs from the earlier reference");
        }
        // 4. Flapping between collapsed and good frames never adopts the wrong path
        //    and never leaves a stale retention flag on accepted frames.
        {
            Rig rig = warmed(0.5f);
            rig.step(7.7, 20.5, 0.0);
            for (int round = 0; round < 6; ++round) {
                for (int k = 0; k < 2; ++k) {
                    const auto e = rig.step(8.2, 12.4, 3.0, 1.0);
                    require(!e.path_valid && e.path_retained, "flapping: collapsed frame not held");
                }
                const auto back = rig.step(7.7, 20.5, 0.0, 1.0);
                require(back.path_valid && !back.path_retained, "flapping: good frame not accepted cleanly");
                require(std::abs(local_y(back, 8.0) - world_path(8.0 + rig.px)) < 0.35,
                        "flapping: reference moved to the wrong path");
            }
        }
        // 5. Reject reasons other than temporal_jump are retainable too.
        {
            Rig rig = warmed(0.5f);
            rig.step(7.7, 20.5, 0.0);
            auto e = rig.step(8.2, 11.9, 0.0, 1.0);          // short but consistent: weak_geometry
            require(!e.path_valid && std::string(e.path_reason) == "weak_geometry" && e.path_retained,
                    "weak_geometry reject was not retainable");
            e = rig.step(8.2, 9.4, 0.0, 1.0);                // too few points
            require(!e.path_valid && std::string(e.path_reason) == "insufficient_points" && e.path_retained,
                    "insufficient_points reject was not retainable");
        }
        // 6. Reference that was never wide, never near-field trusted, or has run out
        //    of forward coverage is not retained.
        {
            Rig rig = warmed(0.5f);
            rig.warm(8.0, 13.0, 40);                         // narrow fit becomes the reference
            const auto e = rig.step(8.2, 12.4, 3.0, 1.0);
            require(!e.path_valid && !e.path_retained, "a narrow earlier fit was reported as retainable");
        }
        {
            Rig rig(0.5f);
            const auto early = rig.warm(12.5, 25.0, 4);      // far window, no history: near field untrusted
            require(early.path_valid && !early.nearfield_trusted, "expected an untrusted early fit");
            const auto e = rig.step(8.2, 12.4, 3.0, 1.0);
            require(!e.path_valid && !e.path_retained, "an untrusted reference was reported as retainable");
        }
        {
            Rig rig = warmed(0.5f);
            rig.step(7.7, 20.5, 0.0);
            bool lost = false;
            for (int k = 0; k < 16 && !lost; ++k) {          // 6 m/s: the old reference runs out of road
                const auto e = rig.step(8.2, 11.9, 0.0, 6.0); // weak_geometry every frame (no temporal check)
                require(!e.path_valid, "short view was accepted");
                if (!e.path_retained) lost = true;
            }
            require(lost, "retention continued after the reference no longer reached the lookahead");
        }
        // 7. Consistent narrow view and model failure are unaffected.
        {
            Rig rig = warmed(0.5f);
            const auto e = rig.step(8.2, 12.4, 0.0, 1.9);
            require(e.path_valid && !e.path_retained, "guard interfered with a consistent narrow view");
        }
        {
            Rig rig = warmed(0.5f);
            visionpilot::models::AutoSteerOutput invalid;
            invalid.valid = false;
            const auto pose = rig.advance(1.9);
            const auto e = rig.fusion.update(invalid, {}, 0.2f, pose);
            require(!e.path_valid && !e.path_retained, "invalid model output was reported as retainable");
        }
        std::cout << "Window-collapse retention scenarios passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

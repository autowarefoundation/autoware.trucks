#include <fusion/lateral_fusion.hpp>

#include <algorithm>
#include <cmath>
#include <logging/logger.hpp>
#include <numeric>
#include <limits>
#include <sstream>
#include <iomanip>
#include <string_view>

namespace visionpilot::fusion {
namespace {
using visionpilot::PathPoint;

struct Fit {
    bool valid = false;
    double a = 0, b = 0, c = 0, rmse = 0;
};

// Centered, scaled Huber regression. Deterministic for identical observations.
Fit robust_fit(const std::vector<PathPoint>& points, bool quadratic)
{
    if (points.size() < (quadratic ? 5u : 3u)) return {};
    double center = 0;
    for (const auto& p : points) center += p.x_m;
    center /= points.size();
    const double scale = std::max(1.0, (points.back().x_m-points.front().x_m)/2.0);
    std::vector<double> weights(points.size(), 1.0);
    cv::Mat solution;
    const int columns = quadratic ? 3 : 2;
    for (int iteration=0; iteration<4; ++iteration) {
        cv::Mat design(points.size(), columns, CV_64F), target(points.size(), 1, CV_64F);
        for (size_t i=0; i<points.size(); ++i) {
            const double t = (points[i].x_m-center)/scale;
            // Balance pixel-row density by metre bins rather than allowing
            // the tightly packed near rows to dominate the whole road shape.
            size_t density = 0;
            for (const auto& p : points)
                if (std::abs(p.x_m-points[i].x_m) < .5) ++density;
            const double w = std::sqrt(weights[i]/std::max<size_t>(1,density));
            design.at<double>(i,0)=w;
            design.at<double>(i,1)=w*t;
            if (quadratic) design.at<double>(i,2)=w*t*t;
            target.at<double>(i)=w*points[i].y_m;
        }
        if (!cv::solve(design,target,solution,cv::DECOMP_SVD)) return {};
        for (size_t i=0; i<points.size(); ++i) {
            const double t=(points[i].x_m-center)/scale;
            const double prediction=solution.at<double>(0)+solution.at<double>(1)*t
                +(quadratic ? solution.at<double>(2)*t*t : 0.0);
            const double residual=std::abs(points[i].y_m-prediction);
            weights[i]=residual <= .20 ? 1.0 : .20/residual;
        }
    }
    Fit fit;
    fit.a=quadratic ? solution.at<double>(2)/(scale*scale) : 0.0;
    fit.b=solution.at<double>(1)/scale-2*fit.a*center;
    fit.c=solution.at<double>(0)-solution.at<double>(1)*center/scale+fit.a*center*center;
    double error=0, mass=0;
    for (size_t i=0; i<points.size(); ++i) {
        const auto& p=points[i];
        const double residual=fit.a*p.x_m*p.x_m+fit.b*p.x_m+fit.c-p.y_m;
        error+=weights[i]*residual*residual; mass+=weights[i];
    }
    fit.rmse=std::sqrt(error/std::max(1.0,mass));
    fit.valid=std::isfinite(fit.a)&&std::isfinite(fit.b)&&std::isfinite(fit.c);
    return fit;
}

double path_difference(const std::vector<PathPoint>& a, const std::vector<PathPoint>& b,
                       double start, double end)
{
    std::vector<double> differences;
    for (double x=start; x<=end; x+=2.0) {
        double ay,by,yaw;
        if (visionpilot::path_at_x(a,x,ay,yaw) && visionpilot::path_at_x(b,x,by,yaw))
            differences.push_back(std::abs(ay-by));
    }
    if (differences.empty()) return 0.0;
    std::sort(differences.begin(),differences.end());
    return differences[differences.size()/2];
}

// A global Huber initialization can sit between two road-shape regimes and
// miss a valid majority. Only on failure, search deterministic, well-separated
// triples; keep the same 35cm / 60% support and downstream geometry checks.
std::vector<PathPoint> consensus_points(const std::vector<PathPoint>& points)
{
    std::vector<PathPoint> best;
    double best_error=std::numeric_limits<double>::infinity();
    for(size_t i=0;i<points.size();++i) for(size_t j=i+1;j<points.size();++j)
        for(size_t k=j+1;k<points.size();++k) {
            const auto& p=points[i];const auto& q=points[j];const auto& r=points[k];
            if(q.x_m-p.x_m<1. || r.x_m-q.x_m<1. || r.x_m-p.x_m<5.)continue;
            const double slope1=(q.y_m-p.y_m)/(q.x_m-p.x_m);
            const double slope2=(r.y_m-q.y_m)/(r.x_m-q.x_m);
            const double a=(slope2-slope1)/(r.x_m-p.x_m);
            const double b=slope1-a*(p.x_m+q.x_m),c=p.y_m-a*p.x_m*p.x_m-b*p.x_m;
            std::vector<PathPoint> candidate;double error=0;
            for(const auto& x:points) {
                const double residual=std::abs(a*x.x_m*x.x_m+b*x.x_m+c-x.y_m);
                if(residual<=.35)candidate.push_back(x);
                error+=std::pow(std::min(.35,residual),2);
            }
            if(candidate.size()>best.size() || (candidate.size()==best.size()&&error<best_error)) {
                best=std::move(candidate);best_error=error;
            }
        }
    if(best.size()<12)return {};
    const auto refined=robust_fit(best,true);
    if(!refined.valid)return {};
    std::vector<PathPoint> result;
    for(const auto& p:points)
        if(std::abs(refined.a*p.x_m*p.x_m+refined.b*p.x_m+refined.c-p.y_m)<=.35)result.push_back(p);
    return result;
}

void extract_geometry(LateralFusionEstimate& out)
{
    double y=0, yaw=0, raw_y=0, raw_yaw=0;
    if (!visionpilot::path_at_x(out.reference,0,y,yaw)) return;
    const double pair_yaw=yaw;                       // two-sample heading: kept for diagnostics only
    visionpilot::path_heading_chord(out.reference,0,yaw);
    if (!visionpilot::path_at_x(out.raw_reference,0,raw_y,raw_yaw)) {
        raw_y=y; raw_yaw=yaw;
    } else {
        visionpilot::path_heading_chord(out.raw_reference,0,raw_yaw);
    }
    out.cte_m=y; out.yaw_rad=yaw; out.yaw_pair_rad=pair_yaw;
    out.raw_cte_m=raw_y; out.raw_yaw_rad=raw_yaw;
    double ym,y0,yp,unused;
    if (visionpilot::path_at_x(out.reference,5,ym,unused)
        && visionpilot::path_at_x(out.reference,6,y0,unused)
        && visionpilot::path_at_x(out.reference,7,yp,unused)) {
        const double slope=(yp-ym)/2.0;
        out.curvature=(yp-2*y0+ym)/std::pow(1+slope*slope,1.5);
    }
    out.raw_path_curvature=out.curvature;
    out.valid=true;
}
} // namespace

void rebase_reference(LateralFusionEstimate& out, const visionpilot::Pose2D& target)
{
    if (!out.reference_pose.valid || !target.valid || out.reference.empty()) return;
    const auto original=out.reference_pose;
    double observed_y=0,observed_yaw=0;
    const bool have_observed=visionpilot::path_at_x(out.raw_reference,out.path_x_min_m,observed_y,observed_yaw);
    visionpilot::change_path_frame(out.reference,original,target);
    visionpilot::change_path_frame(out.raw_reference,original,target);
    if (have_observed) {
        const auto near=visionpilot::change_path_frame({out.path_x_min_m,observed_y},original,target);
        out.path_x_min_m=std::max(0.0,near.x_m);
    }
    out.reference_pose=target;
    extract_geometry(out);
}

LateralFusionEstimate LateralFusion::update_reference(
    const models::AutoSteerOutput& steer, float dt, const visionpilot::Pose2D& pose)
{
    const double now=pose.valid ? pose.stamp_s : reference_time_s_+dt;
    if (now < reference_time_s_-.1) reset();
    reference_time_s_=now;
    auto previous=previous_reference_;
    if (previous.reference_pose.valid && pose.valid) {
        visionpilot::change_path_frame(previous.reference,previous.reference_pose,pose);
        visionpilot::change_path_frame(previous.raw_reference,previous.reference_pose,pose);
    }
    previous.reference_pose=pose;
    size_t projected_count=0;
    std::vector<WorldPt> projected;
    std::vector<PathPoint> points;
    auto point_list=[](const auto& values, const auto& format) {
        std::ostringstream stream;
        stream << std::fixed << std::setprecision(2);
        bool first=true;
        for (const auto& value : values) {
            if (!first) stream << ';';
            format(stream,value);
            first=false;
        }
        return stream.str();
    };
    auto log_evidence=[&](const char* reason) {
        std::ostringstream raw;
        raw << std::fixed << std::setprecision(3);
        bool first=true;
        for (size_t i=0;i<steer.xp.size();++i) {
            if (!std::isfinite(steer.xp[i]) || !std::isfinite(steer.h_vector[i])) continue;
            if (!first) raw << ';';
            raw << i << ':' << steer.xp[i] << '/' << steer.h_vector[i];
            first=false;
        }
        const auto projected_text=point_list(projected,[](auto& stream,const auto& p) {
            stream << p.x << ',' << p.y;
        });
        const auto accepted_text=point_list(points,[](auto& stream,const auto& p) {
            stream << p.x_m << ',' << p.y_m;
        });
        std::vector<PathPoint> previous_sample;
        for (double x=0.;x<=12.;x+=2.) {
            double y,yaw;
            if (visionpilot::path_at_x(previous.reference,x,y,yaw))
                previous_sample.push_back({x,y});
        }
        const auto previous_text=point_list(previous_sample,[](auto& stream,const auto& p) {
            stream << p.x_m << ',' << p.y_m;
        });
        VP_INFO("[TruckPathEvidence] reason=%s pose_valid=%s stamp=%.3f pose=(%.3f,%.3f,%.3f) "
                "model_valid=%s raw[i:xp/conf]=%s projected[x/y]=%s accepted[x/y]=%s previous[x/y]=%s",
                reason,pose.valid ? "yes":"no",now,pose.x_m,pose.y_m,pose.yaw_rad,
                steer.valid ? "yes":"no",raw.str().c_str(),projected_text.c_str(),
                accepted_text.c_str(),previous_text.c_str());
    };
    // A reject can hand back the earlier reference as a usable path only when
    // the guard is enabled, the model itself is still valid, and the earlier fit
    // was wide and near-field trusted (a collapsed window must not renew a
    // reference that was never well supported).
    const auto retainable=[&](const char* reason) {
        if (cfg_.window_collapse_ratio<=0.f) return false;
        const std::string_view why(reason);
        if (why!="temporal_jump" && why!="weak_geometry"
            && why!="insufficient_points" && why!="insufficient_inliers") return false;
        return previous.valid && previous.reference.size()>2 && previous.nearfield_trusted
            && previous.path_x_max_m-previous.path_x_min_m>=cfg_.retain_min_span_m
            && previous.reference.back().x_m>=cfg_.retain_min_ahead_m;
    };
    auto reject=[&](const char* reason,int count,int inliers,
                    double candidate_xmin=std::numeric_limits<double>::quiet_NaN(),
                    double candidate_xmax=std::numeric_limits<double>::quiet_NaN(),
                    double candidate_rmse=std::numeric_limits<double>::quiet_NaN(),
                    int near_count=0,
                    double near_rmse=std::numeric_limits<double>::quiet_NaN(),
                    double path_delta=std::numeric_limits<double>::quiet_NaN(),
                    double candidate_delta=std::numeric_limits<double>::quiet_NaN()) {
        const bool retained=retainable(reason);
        VP_INFO("[TruckPathReject] reason=%s projected=%zu candidate_pts=%d inliers=%d "
                "candidate_span=[%.2f,%.2f]m rmse=%.3fm near_pts=%d near_rmse=%.3fm "
                "temporal_delta=%.3fm candidate_delta=%.3fm candidate_age=%.3fs retained=%s",
                reason, projected_count, count, inliers, candidate_xmin, candidate_xmax,
                candidate_rmse, near_count, near_rmse, path_delta, candidate_delta,
                candidate_since_s_ < 0.0 ? 0.0 : std::max(0.0, now-candidate_since_s_),
                retained ? "yes" : "no");
        log_evidence(reason);
        previous.path_valid=false; previous.path_reason=reason;
        previous.path_points=count; previous.path_inliers=inliers;
        previous.path_retained=retained;
        extract_geometry(previous);
        return previous;
    };
    if (!steer.valid) return reject("model_invalid",0,0);
    projected=project_waypoints(steer);
    projected_count=projected.size();
    for (const auto& p : projected)
        if (p.x <= cfg_.max_observed_range_m && std::abs(p.y)<12.0) points.push_back({p.x,p.y});
    std::sort(points.begin(),points.end(),[](const auto& a,const auto& b){return a.x_m<b.x_m;});
    if (points.size()<12) return reject("insufficient_points",points.size(),0,
                                        points.empty() ? NAN : points.front().x_m,
                                        points.empty() ? NAN : points.back().x_m);
    const auto first_fit=robust_fit(points,true);
    if (!first_fit.valid) return reject("fit_failed",points.size(),0,
                                        points.front().x_m,points.back().x_m,first_fit.rmse);
    std::vector<PathPoint> inliers;
    for (const auto& p : points)
        if (std::abs(first_fit.a*p.x_m*p.x_m+first_fit.b*p.x_m+first_fit.c-p.y_m)<=.35)
            inliers.push_back(p);
    if (inliers.size()<12 || inliers.size()<.60*points.size())
        inliers=consensus_points(points);
    if (inliers.size()<12 || inliers.size()<.60*points.size())
        return reject("insufficient_inliers",points.size(),inliers.size(),
                      points.front().x_m,points.back().x_m,first_fit.rmse);
    const auto fit=robust_fit(inliers,true);
    const double xmin=inliers.front().x_m,xmax=inliers.back().x_m;
    // Tight turns can expose a short but internally consistent segment as
    // road geometry leaves the camera view.  Four metres still requires the
    // existing 12 points, 60% consensus, low RMSE, and near-field line fit.
    if (xmax-xmin<4 || !fit.valid || fit.rmse>.30)
        return reject("weak_geometry",points.size(),inliers.size(),xmin,xmax,fit.rmse);
    std::vector<PathPoint> near;
    for (const auto& p : inliers) if (p.x_m<=xmin+cfg_.near_line_span_m) near.push_back(p);
    const auto line=robust_fit(near,false);
    if (!line.valid) return reject("weak_geometry",points.size(),inliers.size(),
                                   xmin,xmax,fit.rmse,near.size(),line.rmse);
    const double slope=std::clamp(line.b,-.7,.7);
    const double anchor=fit.a*xmin*xmin+fit.b*xmin+fit.c;
    const double slope_correction=slope-(2*fit.a*xmin+fit.b);
    LateralFusionEstimate out;
    out.path_valid=out.valid=true; out.path_reason="ok";
    out.path_points=points.size(); out.path_inliers=inliers.size(); out.fit_rmse_m=fit.rmse;
    out.path_a=fit.a; out.path_b=fit.b; out.path_c=fit.c;
    out.path_x_min_m=xmin; out.path_x_max_m=xmax;
    out.reference_pose=pose; out.reference_stamp_s=now;
    for (double x=-10; x<=xmax; x+=.5) {
        const double s=x-xmin;
        // The unseen interval uses a bounded local tangent, never a long
        // quadratic extension. The observed curve joins with the same tangent.
        const double y=s<0 ? anchor+slope*s
            : fit.a*x*x+fit.b*x+fit.c+std::exp(-s/5.0)*slope_correction*s;
        out.raw_reference.push_back({x,y});
    }
    const double temporal_end=std::min(xmax,xmin+12);
    const double temporal_delta=previous.reference.size()>2
        ? path_difference(out.raw_reference,previous.reference,xmin,temporal_end) : 0.0;
    if (previous.reference.size()>2 && temporal_delta>cfg_.temporal_jump_threshold_m) {
        auto candidate=candidate_reference_;
        if (candidate_pose_.valid&&pose.valid) visionpilot::change_path_frame(candidate,candidate_pose_,pose);
        const double candidate_delta=candidate.empty() ? NAN
            : path_difference(out.raw_reference,candidate,xmin,temporal_end);
        if (candidate.empty() || candidate_delta>cfg_.temporal_candidate_delta_m)
            candidate_since_s_=now;
        candidate_reference_=out.raw_reference; candidate_pose_=pose;
        // A candidate that both disagrees with the reference and covers far
        // less road than the last fit is the signature of a view that collapsed
        // (barrier, tight bend); do not let it replace a well supported
        // reference after only the ordinary short confirmation.
        const double previous_span=previous.path_x_max_m-previous.path_x_min_m;
        const bool window_collapsed=cfg_.window_collapse_ratio>0.f && previous_span>0.0
            && (xmax-xmin)<cfg_.window_collapse_ratio*previous_span;
        const double required_stable_s=window_collapsed
            ? std::max<double>(cfg_.temporal_candidate_stable_s,cfg_.collapse_candidate_stable_s)
            : cfg_.temporal_candidate_stable_s;
        if (now-candidate_since_s_<required_stable_s)
            return reject("temporal_jump",points.size(),inliers.size(),xmin,xmax,fit.rmse,
                          near.size(),line.rmse,temporal_delta,candidate_delta);
        if (window_collapsed)
            VP_INFO("[TruckPathCollapse] accepted collapsed candidate after %.2fs span=%.1fm previous_span=%.1fm delta=%.2fm",
                    now-candidate_since_s_,xmax-xmin,previous_span,temporal_delta);
        previous={}; observations_.clear();
    }
    candidate_reference_.clear(); candidate_since_s_=-1;
    observations_.erase(std::remove_if(observations_.begin(),observations_.end(),
        [&](const auto& p){return now-p.stamp_s>cfg_.path_memory_s;}),observations_.end());
    std::vector<PathPoint> history;
    if (pose.valid) {
        const double c=std::cos(pose.yaw_rad),s=std::sin(pose.yaw_rad);
        for (const auto& p : observations_) {
            const double dx=p.world.x_m-pose.x_m,dy=p.world.y_m-pose.y_m;
            const PathPoint local{c*dx+s*dy,-s*dx+c*dy};
            if (local.x_m>=-10 && local.x_m<xmin && std::abs(local.y_m)<12) history.push_back(local);
        }
        std::sort(history.begin(),history.end(),[](const auto& a,const auto& b){return a.x_m<b.x_m;});
        for (const auto& p : inliers)
            observations_.push_back({{pose.x_m+c*p.x_m-s*p.y_m,pose.y_m+s*p.x_m+c*p.y_m},now});
        if (observations_.size()>4000) observations_.erase(observations_.begin(),observations_.end()-4000);
    }
    out.reference=out.raw_reference;
    bool history_at_origin=false;
    const double alpha=std::clamp(static_cast<double>(dt)/(.20+dt),.1,1.0);
    for (auto& p : out.reference) {
        bool supported=false;
        if (p.x_m<xmin && !history.empty()) {
            std::vector<PathPoint> local;
            for (const auto& h : history) if (std::abs(h.x_m-p.x_m)<=1.5) local.push_back(h);
            if (local.size()>=4 && local.front().x_m<=p.x_m && local.back().x_m>=p.x_m
                && local.back().x_m-local.front().x_m>.8) {
                auto local_fit=robust_fit(local,false);
                if (local_fit.valid && local_fit.rmse<.25) {
                    const double historic=local_fit.b*p.x_m+local_fit.c;
                    // Blend out near the boundary of fresh observation support.
                    const double weight=std::clamp((xmin-p.x_m)/3.0,0.0,1.0);
                    p.y_m=weight*historic+(1-weight)*p.y_m;
                    supported=true; out.history_used=true;
                    if (std::abs(p.x_m)<.25) history_at_origin=true;
                }
            }
        }
        double old_y,unused;
        if (!supported && previous.reference.size()>2
            && visionpilot::path_at_x(previous.reference,p.x_m,old_y,unused))
            p.y_m=old_y+alpha*(p.y_m-old_y);
    }
    // When history supports the near interval it is also the independent raw
    // geometric measurement there; a remote extrapolation must not invalidate it.
    if (history_at_origin) {
        for (auto& p : out.raw_reference) if (p.x_m<xmin-3) {
            double y,unused;
            if (visionpilot::path_at_x(out.reference,p.x_m,y,unused)) p.y_m=y;
        }
    }
    const double extrapolation=std::max(0.0,xmin);
    const double curvature=std::abs(2*fit.a);
    out.cte_stddev_m=.10+line.rmse+.02*extrapolation+.25*curvature*extrapolation*extrapolation;
    out.nearfield_trusted=history_at_origin || (extrapolation<=12 && out.cte_stddev_m<=.40);
    if (history_at_origin) out.cte_stddev_m=.15;
    extract_geometry(out);
    if (previous.valid) {
        out.cte_rate_mps=(out.cte_m-previous.cte_m)/std::max(.02f,dt);
        out.yaw_rate_rps=visionpilot::wrap_angle(out.yaw_rad-previous.yaw_rad)/std::max(.02f,dt);
    }
    previous_reference_=out;
    return out;
}
} // namespace visionpilot::fusion

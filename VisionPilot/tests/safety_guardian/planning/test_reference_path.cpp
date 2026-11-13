#include <fusion/lateral_fusion.hpp>
#include <planning/planning.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

void require(bool ok,const char* message) { if (!ok) throw std::runtime_error(message); }

visionpilot::models::AutoSteerOutput pixels(double lateral,double jitter=0)
{
    visionpilot::models::AutoSteerOutput out; out.valid=true;
    for(int i=0;i<64;++i) {
        const double x=51.2-.1*i*511/63;
        const double y=lateral+jitter*std::sin(i*1.7);
        out.xp[i]=(5.12-y)/10.24;
        out.h_vector[i]=x>=10&&x<=32 ? 1.0 : 0.0;
    }
    return out;
}

int main()
{
    try {
        visionpilot::fusion::LateralFusion::Config cfg; cfg.robust_path=true; cfg.reference_x_m=0;
        visionpilot::fusion::LateralFusion fusion(cfg);
        fusion.set_H((cv::Mat_<double>(3,3)<<0,-.1,51.2,-.01,0,5.12,0,0,1));
        auto first=fusion.update(pixels(1),{},.1,{true,1,0,0,0});
        require(first.path_valid&&first.reference.size()>20,"Missing sampled reference");
        auto moved=fusion.update(pixels(.8),{},.3,{true,1.3,0,.2,0});
        require(moved.path_valid&&std::abs(moved.cte_m-.8)<.03,
                "Motion compensation turned ego movement into filter disagreement");
        auto noisy=fusion.update(pixels(.8,.05),{},.3,{true,1.6,0,.2,0});
        require(noisy.path_valid&&std::abs(noisy.cte_m-moved.cte_m)<.30,
                "Small visible-point perturbation produced a large near-field jump");
        for(double heading:{-.15,.15}) {
            Planner planner(3,5.8);
            const double offset=6.8;
            double rear_x=-offset*std::cos(heading),rear_y=-offset*std::sin(heading);
            double yaw=heading,peak=0,front_y=0;
            for(int tick=0;tick<100;++tick) {
                const double front_x=rear_x+offset*std::cos(yaw);
                front_y=rear_y+offset*std::sin(yaw);
                std::vector<visionpilot::PathPoint> path;
                for(double local_x=-10;local_x<=40;local_x+=.5) {
                    // Exact world straight road y=0, expressed at the bumper.
                    path.push_back({local_x,-front_y/std::cos(yaw)-std::tan(yaw)*local_x});
                }
                auto plan=planner.compute_path_plan(path,3,5.8,offset,10,true,false,3,150,.18);
                const double delta=plan.steering.front();
                if (tick==0) require(delta*heading<0&&std::abs(delta)>.03,"Insufficient heading correction");
                for(int sub=0;sub<10;++sub) {
                    rear_x+=3*std::cos(yaw)*.01;
                    rear_y+=3*std::sin(yaw)*.01;
                    yaw+=3/5.8*std::tan(delta)*.01;
                }
                front_y=rear_y+offset*std::sin(yaw);
                peak=std::max(peak,std::abs(front_y));
            }
            require(peak<1.4&&std::abs(front_y)<.5,"Correct straight reference failed to converge");
            std::cout<<"heading="<<heading<<" peak_bumper_cte="<<peak<<" final="<<front_y<<'\n';
        }
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
